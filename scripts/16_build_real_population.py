"""
16_build_real_population.py — 下载 WorldPop 全球 1km 人口镶嵌图并重采样为 population.nc

项目代号: PAH_THYROID_2026

目标 (解决暂缓项 SEN-12):
    用 WorldPop 全球 1km 人口镶嵌图 (30 弧秒, ~1km, EPSG:4326) 替换当前退化的
    "均匀陆地近似"人口网格, 生成与 0.1° 排放网格对齐的真实人口栅格:
        output/population/population.nc
    生成后 cfg.population_nc_path() 会自动优先返回该真实文件, 01_exposure_country.py
    的 pop_weight_flag 将从 degraded_uniform 自动切换为 real, 无需改动其它代码。

数据来源:
    WorldPop "Unconstrained global mosaics 2000-2020" (wpgp1km), 1km 分辨率。
    REST API: https://www.worldpop.org/rest/data/pop/wpgp1km
    直链(2020): https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/0_Mosaicked/ppp_2020_1km_Aggregated.tif
    许可: CC BY 4.0 (需引用 WorldPop, University of Southampton)

重采样策略:
    WorldPop 30 弧秒 (=1/120 度) 恰好是 0.1 度 (=360 弧秒) 的 1/12。
    采用"求和"重采样 (Resampling.sum / 逐块求和), 而非均值: 因为人口加权需
    用"每 0.1° 格内人口总数"作权重 (PW = Σ E·Pop / Σ Pop), 求和可保证总人口守恒。

依赖 (尽量少):
    核心 IO 优先用 rasterio (推荐, 支持窗口读取与 warp 求和); 若未安装则回退到
    tifffile 整读 + 纯 numpy 逐块求和。xarray/numpy 必须已装。

用法:
    # 正式下载 2020 全球镶嵌图并生成 population.nc (需能访问 WorldPop):
    python scripts/16_build_real_population.py

    # 离线自测 (无需网络, 用合成 30弧秒 栅格验证重采样与 nc 写入正确):
    python scripts/16_build_real_population.py --test

    # 其它参数:
    #   --year 2020          指定年份
    #   --url <直链>         覆盖下载地址
    #   --no-download        跳过下载 (使用已有 .tif)
    #   --keep-tif           保留下载的 GeoTIFF (默认处理完删除以省磁盘)
"""
import os
import sys
import ssl
import json
import time
import argparse
import importlib.util
import urllib.request
import urllib.error

import numpy as np
import xarray as xr

# ---- 加载 00_config.py (数字开头模块名不能直接 import) ----
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

POP_DIR = os.path.join(cfg.OUTPUT_DIR, "population")
REAL_NC = os.path.join(POP_DIR, "population.nc")
TIF_DIR = os.path.join(POP_DIR, "worldpop")
SOURCE_TXT = os.path.join(POP_DIR, "SOURCE.txt")

_UA = {"User-Agent": "Mozilla/5.0 (research; pah-thyroid population build)"}
_TIMEOUT = 120

# 部分网络环境 TLS 校验异常; 放宽以完成下载 (仅研究用途)。
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE

# WorldPop 直链模板与默认年份
WP_DIRECT_URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020/"
                 "{year}/0_Mosaicked/ppp_{year}_1km_Aggregated.tif")
WP_REST_ROOT = "https://www.worldpop.org/rest/data"


def _reference_grid():
    """读取排放网格坐标 (lat, lon, 0.1°) 作为重采样目标。"""
    import warnings
    ref_path = cfg.compound_nc_path(cfg.TARGET_COMPOUND, 2020)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = xr.open_dataset(ref_path)
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    ds.close()
    return lat, lon


def resolve_url(year):
    """优先经 REST API 解析官方直链; 失败则回退模板直链。"""
    api = f"{WP_REST_ROOT}/pop/wpgp1km"
    try:
        req = urllib.request.Request(api, headers=_UA)
        with urllib.request.urlopen(req, timeout=60, context=_SSL_CTX) as r:
            d = json.loads(r.read())
        items = [x for x in d.get("data", []) if str(x.get("popyear")) == str(year)]
        if items:
            files = items[0].get("files") or []
            if files:
                return files[0], api
    except Exception as e:
        print(f"  [warn] REST 解析失败, 回退模板直链: {type(e).__name__}: {e}")
    return WP_DIRECT_URL.format(year=year), None


def download(url, dest, max_retries=3):
    """带断点续传与进度打印的下载。返回最终字节数。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    existing = os.path.getsize(dest) if os.path.isfile(dest) else 0

    for attempt in range(max_retries):
        headers = dict(_UA)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=_TIMEOUT, context=_SSL_CTX) as resp:
                total = resp.headers.get("Content-Length")
                total = int(total) if total and total.isdigit() else None
                mode = "ab" if existing > 0 else "wb"
                # 若服务器忽略 Range (返回 200 全量), 则覆盖重下
                if existing > 0 and resp.status == 200:
                    mode = "wb"
                    existing = 0
                got = existing
                with open(dest, mode) as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
                        if total:
                            pct = got / total * 100
                            print(f"\r  下载中 {got/1e6:.0f}/{total/1e6:.0f} MB ({pct:.1f}%)   ",
                                  end="", flush=True)
                print()
                return got
        except Exception as e:
            print(f"\n  [warn] 下载尝试 {attempt + 1} 失败: {type(e).__name__}: {e}")
            existing = os.path.getsize(dest) if os.path.isfile(dest) else 0
            time.sleep(3)
    raise RuntimeError(f"下载失败 (已重试 {max_retries} 次): {url}")


# --------------------------------------------------------------------------
# 核心重采样 (纯 numpy, 可离线自测)
# --------------------------------------------------------------------------
def sum_aggregate(arr, gt, lat, lon, chunk_rows=200):
    """把源栅格按"求和"聚合到目标网格 (0.1° 排放网格)。

    参数
    ----
    arr : (H, W) 源人口栅格 (float32/float64), 行 0 = 北, 列 0 = 西。
    gt  : GDAL 风格 6 元组 geotransform (origin_lon, pixel_w, 0, origin_lat, 0, -pixel_h)。
    lat, lon : 目标网格中心坐标 (升序, 均匀步长 0.1°)。
    chunk_rows : 每次处理源行数 (内存控制)。

    返回 (n_lat, n_lon) float64, 每格 = 该 0.1° 格内源人口之和。
    """
    H, W = arr.shape
    n_lat, n_lon = len(lat), len(lon)
    lat_step = lat[1] - lat[0]
    lon_step = lon[1] - lon[0]
    lat_min = lat[0] - lat_step / 2.0
    lon_min = lon[0] - lon_step / 2.0

    # 源像素中心 -> 目标格索引 (浮点 floor 到目标格边缘)
    def centers(idx0, n, origin, pix):
        return origin + (idx0 + np.arange(n, dtype=np.float64) + 0.5) * pix

    acc = np.zeros((n_lat, n_lon), dtype=np.float64)
    n_total = 0
    for r0 in range(0, H, chunk_rows):
        R = min(chunk_rows, H - r0)
        row_lat = centers(r0, R, gt[3], gt[5])            # (R,) 行中心纬度
        col_lon = centers(0, W, gt[0], gt[1])             # (W,) 列中心经度
        trow = np.floor((row_lat - lat_min) / lat_step).astype(np.int64)
        tcol = np.floor((col_lon - lon_min) / lon_step).astype(np.int64)
        valid_row = (trow >= 0) & (trow < n_lat)
        valid_col = (tcol >= 0) & (tcol < n_lon)

        block = arr[r0:r0 + R].astype(np.float64, copy=False)
        # 向量化聚合: 先展平有效像素
        ridx = np.repeat(trow[:, None], W, axis=1).ravel()
        cidx = np.broadcast_to(tcol[None, :], (R, W)).ravel()
        vals = block.ravel()
        valid = (valid_row[:, None] & valid_col[None, :]).ravel()
        if valid.any():
            flat = ridx[valid] * n_lon + cidx[valid]
            acc += np.bincount(flat, weights=vals[valid],
                               minlength=n_lat * n_lon).reshape(n_lat, n_lon)
        n_total += R * W
    return acc


def read_geotransform_rasterio(path):
    """用 rasterio 读取源栅格元数据, 返回 (arr_reader_fn, gt, shape)。"""
    import rasterio
    with rasterio.open(path) as src:
        gt = src.transform.to_gdal()
        H, W = src.height, src.width
        nodata = src.nodata
        def reader(r0, R):
            return src.read(1, window=((r0, r0 + R), (0, W)))
        return reader, gt, (H, W), nodata


def load_source(path):
    """载入源 GeoTIFF, 返回 (row_reader_callable, gt, (H, W), nodata)。

    优先 rasterio (窗口读取, 内存友好); 回退 tifffile 整读 (内存较大)。
    """
    try:
        return read_geotransform_rasterio(path)
    except ImportError:
        print("  [info] 未安装 rasterio, 回退 tifffile 整读 (大文件需较大内存)。")
    except Exception as e:
        print(f"  [warn] rasterio 读取失败 ({type(e).__name__}: {e}), 回退 tifffile。")

    import tifffile
    tf = tifffile.TiffFile(path)
    page = tf.pages[0]
    H, W = page.shape
    arr = page.asarray().astype(np.float64)
    tf.close()
    gt = _tifffile_geotransform(page)
    return (lambda r0, R: arr[r0:r0 + R]), gt, (H, W), None


def _tifffile_geotransform(page):
    """从 tifffile 页面标签解析 GDAL geotransform。"""
    tags = page.tags
    # ModelTiepointTag (33922) = (i,j,k,x,y,z); x=origin_lon, y=origin_lat
    origin_lon, origin_lat = 0.0, 0.0
    if "ModelTiepointTag" in tags:
        v = tags["ModelTiepointTag"].value
        origin_lon, origin_lat = float(v[3]), float(v[4])
    # ModelPixelScaleTag (33550) = (sx, sy, sz)
    sx = sy = 1.0
    if "ModelPixelScaleTag" in tags:
        v = tags["ModelPixelScaleTag"].value
        sx, sy = float(v[0]), float(v[1])
    return (origin_lon, sx, 0.0, origin_lat, 0.0, -sy)


def build_population_nc(lat, lon, year, keep_tif, url_override=None):
    """下载/读取源栅格并重采样, 写出 population.nc。返回结果 dict。"""
    url = url_override or resolve_url(year)[0]
    fname = f"ppp_{year}_1km_Aggregated.tif"
    tif_path = os.path.join(TIF_DIR, fname)

    if not os.path.isfile(tif_path):
        print(f"下载 WorldPop {year} 全球 1km 镶嵌图 ...")
        print(f"  URL: {url}")
        got = download(url, tif_path)
        print(f"  下载完成: {got/1e6:.1f} MB -> {tif_path}")
    else:
        print(f"使用已存在源栅格: {tif_path}")

    print("读取源栅格并重采样 (求和) 到 0.1° ...")
    reader, gt, (H, W), nodata = load_source(tif_path)
    print(f"  源栅格: {H} x {W}, geotransform={tuple(round(x, 7) for x in gt)}")

    n_lat, n_lon = len(lat), len(lon)
    acc = np.zeros((n_lat, n_lon), dtype=np.float64)
    for r0 in range(0, H, 200):
        R = min(200, H - r0)
        block = np.asarray(reader(r0, R), dtype=np.float64)
        if nodata is not None:
            block = np.where(block == nodata, 0.0, block)
        block = np.where(block < 0, 0.0, block)  # 负值视为无效(海洋/缺失)
        acc += sum_aggregate(block, gt, lat, lon, chunk_rows=200)
        print(f"\r  重采样进度 {min(r0 + R, H)/H*100:5.1f}%", end="", flush=True)
    print()

    pop = acc.astype(np.float32)
    total = pop.sum()
    nonzero = int((pop > 0).sum())
    print(f"  重采样完成: 全球总人口 ≈ {total/1e9:.3f} 亿, 非零格 {nonzero:,}/{pop.size:,}")

    _write_nc(pop, lat, lon, year, url)

    if not keep_tif:
        try:
            os.remove(tif_path)
            print(f"  已删除源栅格以省磁盘: {tif_path}")
        except OSError:
            pass

    return {
        "name": f"WorldPop Unconstrained global mosaic {year} (1km, resampled to 0.1 deg)",
        "url": url,
        "year": year,
        "resolution": "0.1 degree (source 30 arc-sec)",
        "local_path": REAL_NC,
        "bytes": os.path.getsize(REAL_NC),
        "degraded": False,
        "total_population": float(total),
    }


def _write_nc(pop, lat, lon, year, url, out_path=None):
    out_path = out_path or REAL_NC
    ds = xr.Dataset(
        data_vars={
            "population": (
                ("lat", "lon"),
                pop,
                {
                    "long_name": "Population count per 0.1 degree cell",
                    "units": "persons per cell",
                    "source": f"WorldPop unconstrained global mosaic {year} (1km), "
                              "sum-aggregated x12 to 0.1 deg",
                    "url": url,
                    "license": "CC BY 4.0 (WorldPop, University of Southampton)",
                },
            )
        },
        coords={
            "lat": ("lat", lat.astype(np.float64), {"units": "degrees_north"}),
            "lon": ("lon", lon.astype(np.float64), {"units": "degrees_east"}),
        },
        attrs={
            "title": f"Real population grid (0.1 deg) from WorldPop {year} 1km",
            "resolution_deg": 0.1,
            "aligned_to": "0.1 degree emission grid",
            "population_weighting": "real",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    encoding = {"population": {"zlib": True, "complevel": 4, "dtype": "float32"}}
    ds.to_netcdf(out_path, encoding=encoding)
    ds.close()
    print(f"  已写出: {out_path}  ({os.path.getsize(out_path)/1e6:.2f} MB)")


def invalidate_cache():
    """删除旧的人口权重缓存, 使 01_exposure_country.py 用新网格重建。"""
    cache = os.path.join(cfg.CACHE_DIR, "pop_weight_0p1.npy")
    if os.path.isfile(cache):
        os.remove(cache)
        print(f"  已清除旧人口权重缓存: {cache}")


def write_source_txt(info):
    lines = [
        "PAH_THYROID_2026 — Population grid SOURCE record (REAL)",
        "=" * 60,
        f"Generated (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
        f"Data source name : {info['name']}",
        f"URL              : {info['url']}",
        f"Year             : {info['year']}",
        f"Resolution       : {info['resolution']}",
        f"Local file       : {info['local_path']}",
        f"File size        : {info['bytes']/1e6:.2f} MB",
        f"Total population : {info['total_population']/1e9:.3f} billion",
        f"Degraded approx? : {'YES — NOT REAL' if info['degraded'] else 'no (REAL population data)'}",
        "",
        "NOTE:",
        "  REAL population grid derived from WorldPop unconstrained global 1km",
        "  mosaic (30 arc-sec), sum-aggregated x12 to the 0.1 degree emission",
        "  grid. Sum (not mean) preserves total population, which is the correct",
        "  weight for population-weighted exposure (PW = SUM(E*Pop)/SUM(Pop)).",
        "  License: CC BY 4.0 — cite WorldPop (www.worldpop.org, University of",
        "  Southampton).",
    ]
    with open(SOURCE_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  已写出 SOURCE.txt -> {SOURCE_TXT}")


# --------------------------------------------------------------------------
# 离线自测
# --------------------------------------------------------------------------
def test_mode():
    """合成 30 弧秒栅格, 验证求和重采样 + population.nc 写入的正确性。"""
    print("=" * 60)
    print("离线自测: 合成 30 弧秒栅格 -> 0.1° 求和重采样")
    print("=" * 60)

    # 合成源: 30 弧秒, 覆盖 lon -1..1, lat -1..1 (2 度), 240x240 像素
    pixel = 1.0 / 120.0
    gt = (-1.0, pixel, 0.0, 1.0, 0.0, -pixel)  # origin_lon=-1, origin_lat=1
    H = W = 240
    rng = np.random.default_rng(cfg.SEED)
    src = rng.integers(0, 10, size=(H, W)).astype(np.float64)  # 每像素 0..9 人

    # 目标 0.1° 网格: lat -1..1 (20), lon -1..1 (20)
    lat = np.linspace(-1.0 + 0.05, 1.0 - 0.05, 20)
    lon = np.linspace(-1.0 + 0.05, 1.0 - 0.05, 20)

    out = sum_aggregate(src, gt, lat, lon)

    # 期望: 每个 0.1° 格 = 12x12 源像素之和。
    # 注意: 源栅格 row 0 = 北纬 (北在上), 而目标 lat 为升序 (row 0 = 南纬),
    # 故聚合结果相对 reshape 分块需垂直翻转 [::-1]。
    expected = src.reshape(20, 12, 20, 12).sum(axis=(1, 3))[::-1, :]
    err = np.abs(out - expected).max()
    total_src = src.sum()
    total_out = out.sum()
    print(f"  源总人口   : {total_src:.0f}")
    print(f"  聚合后总和 : {total_out:.0f}  (守恒误差 {abs(total_src - total_out):.6f})")
    print(f"  最大格误差 : {err:.6f}  (应=0)")
    assert np.isclose(total_src, total_out, atol=1e-6), "总人口不守恒!"
    assert err < 1e-9, f"逐格求和错误: {err}"

    # 用真实发射网格坐标做一个完整尺寸的写入测试 (合成一个稀疏栅格即可)
    lat_full, lon_full = _reference_grid()
    pop_full = np.zeros((len(lat_full), len(lon_full)), dtype=np.float32)
    # 在若干格放已知值, 验证坐标对齐与写入
    pop_full[900, 1800] = 12345.0
    test_nc = os.path.join(POP_DIR, "_test_population.nc")
    _write_nc(pop_full, lat_full, lon_full, 2020, "synthetic-test", out_path=test_nc)
    ds = xr.open_dataset(test_nc)
    assert "population" in ds.data_vars
    assert ds["lat"].shape == lat_full.shape and ds["lon"].shape == lon_full.shape
    assert float(ds["population"].values[900, 1800]) == 12345.0
    ds.close()
    os.remove(test_nc)  # 清理测试文件, 不污染真实 population.nc
    print(f"  population.nc 写入与坐标对齐验证通过 ({lat_full.size}x{lon_full.size})")
    print("自测全部通过 [OK]\n")


def main():
    ap = argparse.ArgumentParser(description="WorldPop 1km -> 0.1° 人口栅格构建")
    ap.add_argument("--test", action="store_true", help="离线自测重采样逻辑")
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--url", default=None, help="覆盖下载直链")
    ap.add_argument("--no-download", action="store_true", help="跳过下载(使用已有 tif)")
    ap.add_argument("--keep-tif", action="store_true", help="保留下载的 GeoTIFF")
    args = ap.parse_args()

    if args.test:
        test_mode()
        return 0

    os.makedirs(POP_DIR, exist_ok=True)
    os.makedirs(TIF_DIR, exist_ok=True)

    lat, lon = _reference_grid()
    print(f"目标网格: {len(lat)} x {len(lon)} (0.1°, 排放网格对齐)")

    info = build_population_nc(lat, lon, args.year, args.keep_tif,
                               url_override=args.url)
    invalidate_cache()
    write_source_txt(info)

    print("\n" + "=" * 60)
    print("完成。汇总:")
    print(f"  数据源      : {info['name']}")
    print(f"  是否真实人口: {'否 (退化)' if info['degraded'] else '是 (真实)'}")
    print(f"  全球总人口  : {info['total_population']/1e9:.3f} 亿")
    print(f"  文件        : {info['local_path']}")
    print(f"  SOURCE.txt  : {SOURCE_TXT}")
    print("\n下一步: 重跑 scripts/01_exposure_country.py, pop_weight_flag 将变为 'real'。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
