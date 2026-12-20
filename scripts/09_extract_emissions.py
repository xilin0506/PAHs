"""
09_extract_emissions.py — 解压排放数据并校验四种 PAHs 齐全 (Task 1)

对 COMPOUNDS 中的每个化合物:
  1. 检查 `{dir}\\TOTALS_emi_nc\\` 下 EXPOSURE_YEARS (1990-2021) 各年 nc 是否齐全;
  2. 若缺失, 查找 `{dir}` 下 `TOTALS_emi_nc*.zip` (文件名可能带 " (1)" 后缀),
     用 zipfile 解压。zip 内为扁平结构 (nc 直接在根 + 一个 _readme.html),
     解压后确保 nc 直接位于 `{dir}\\TOTALS_emi_nc\\` 下且命名正确;
     若 zip 内含子目录, 则把所有 nc 摊平到目标目录;
  3. 校验各年 nc 存在, 并用 xarray 打开 2020 年文件确认可读
     (读取 emissions / lat / lon 变量)。

不修改其它脚本。只读写各化合物自身的 TOTALS_emi_nc 目录。
"""
import os
import sys
import glob
import shutil
import zipfile
import importlib.util
import warnings

# ---- 加载 00_config.py (数字开头模块名不能直接 import) ----
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

import xarray as xr


def target_dir(compound: str) -> str:
    """config 期望的 nc 目录: {BASE_DIR}/{dir}/TOTALS_emi_nc"""
    return os.path.join(cfg.BASE_DIR, cfg.COMPOUNDS[compound]["dir"], "TOTALS_emi_nc")


def missing_years(compound: str):
    """返回 EXPOSURE_YEARS 中在目标目录缺失的年份列表。"""
    missing = []
    for year in cfg.EXPOSURE_YEARS:
        if not os.path.isfile(cfg.compound_nc_path(compound, year)):
            missing.append(year)
    return missing


def find_zip(compound: str):
    """查找该化合物 dir 下的 TOTALS_emi_nc*.zip (含 ' (1)' 后缀变体)。"""
    comp_dir = os.path.join(cfg.BASE_DIR, cfg.COMPOUNDS[compound]["dir"])
    cands = glob.glob(os.path.join(comp_dir, "TOTALS_emi_nc*.zip"))
    return cands[0] if cands else None


def extract_zip(zip_path: str, dst_dir: str):
    """把 zip 内的 .nc 摊平解压到 dst_dir (忽略非 nc 条目如 _readme.html)。

    zip 若为扁平结构则等同于直接解压; 若含子目录, 则只取 basename 摊平。
    """
    os.makedirs(dst_dir, exist_ok=True)
    n_nc = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            base = os.path.basename(info.filename)
            if not base.lower().endswith(".nc"):
                continue
            out_path = os.path.join(dst_dir, base)
            with z.open(info) as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n_nc += 1
    return n_nc


def verify_readable(compound: str, year: int = 2020):
    """用 xarray 打开指定年份 nc, 确认 emissions/lat/lon 变量可读。"""
    path = cfg.compound_nc_path(compound, year)
    if not os.path.isfile(path):
        return False, f"{year} nc 不存在"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = xr.open_dataset(path)
        emis = ds["emissions"]
        lat = ds["lat"]
        lon = ds["lon"]
        shape = tuple(emis.shape)
        nlat = int(lat.size)
        nlon = int(lon.size)
        ds.close()
        return True, f"emissions.shape={shape}, lat={nlat}, lon={nlon}"
    except Exception as e:  # noqa: BLE001
        return False, f"读取失败: {e}"


def process_compound(compound: str):
    dst = target_dir(compound)
    print(f"\n===== {compound} (dir={cfg.COMPOUNDS[compound]['dir']}) =====")
    print(f"  目标目录: {dst}")

    miss = missing_years(compound)
    if miss:
        print(f"  缺失 {len(miss)} 年, 尝试解压 zip ...")
        zpath = find_zip(compound)
        if zpath is None:
            print("  [ERROR] 未找到 TOTALS_emi_nc*.zip, 无法解压")
        else:
            print(f"  找到 zip: {os.path.basename(zpath)}")
            n_nc = extract_zip(zpath, dst)
            print(f"  解压完成, 写入 {n_nc} 个 nc 文件到目标目录")
    else:
        print("  目标目录已齐全, 跳过解压")

    # 重新校验
    miss = missing_years(compound)
    n_files = len(glob.glob(os.path.join(dst, "*.nc")))
    print(f"  nc 文件总数 (目录内, 含 EXPOSURE_YEARS 之外): {n_files}")
    print(f"  EXPOSURE_YEARS ({cfg.EXPOSURE_YEARS[0]}-{cfg.EXPOSURE_YEARS[-1]}) "
          f"缺失年份: {miss if miss else '无'}")

    ok, detail = verify_readable(compound, 2020)
    print(f"  2020 可读性: {'OK' if ok else 'FAIL'} — {detail}")

    return {
        "compound": compound,
        "n_files": n_files,
        "missing": miss,
        "readable_2020": ok,
        "detail_2020": detail,
    }


def main():
    print(f"EXPOSURE_YEARS = {cfg.EXPOSURE_YEARS[0]}..{cfg.EXPOSURE_YEARS[-1]} "
          f"({len(cfg.EXPOSURE_YEARS)} 年)")
    results = [process_compound(c) for c in cfg.COMPOUNDS]

    print("\n" + "=" * 60)
    print("汇总:")
    all_ok = True
    for r in results:
        status = "OK" if (not r["missing"] and r["readable_2020"]) else "FAIL"
        if status != "OK":
            all_ok = False
        print(f"  {r['compound']:5s}: nc={r['n_files']:>3d}, "
              f"缺失={len(r['missing'])}, 2020可读={r['readable_2020']}, [{status}]")
    print("=" * 60)
    print("全部四种化合物 1990-2021 齐全可读" if all_ok else "存在缺失/不可读, 请检查")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
