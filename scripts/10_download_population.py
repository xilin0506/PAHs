"""
10_download_population.py — 下载 / 生成低分辨率人口网格 (Task 2)

项目代号: PAH_THYROID_2026

用途:
    为后续把 0.1 度全球排放网格 (lat 1800, lon 3600; 覆盖 -90~90, -180~180)
    做**人口加权**聚合到国家级, 需要一份低分辨率人口计数栅格
    (0.25 / 0.5 / 1 度), 数据量控制在几十 MB 以内, 可重采样对齐到排放网格。

数据源探测顺序 (按可行性依次 fallback):
    a) SEDAC GPW v4.11 population count 低分辨率 (1度 / 15弧分)
       —— 通常需 NASA Earthdata 登录, 若 403 / 需认证 / 主机不可达则跳过。
    b) WorldPop 全球 1km 太大 (~870MB), 跳过; 尝试是否有粗聚合公开直链。
    c) 其他公开的 ~0.25/1 度 netCDF/GeoTIFF 人口数据直链 (GHSL 等)。
    d) 退化回退方案: 生成与排放网格对齐的"均匀人口近似"栅格
       (每个陆地网格权重相等, 海洋=0), 保存为 netCDF。
       ⚠ 该栅格**不是真实人口**, 仅为管线可跑通的占位; 陆地判定复用
       01_exposure_country.py 的 country_mask 缓存 (>=0 即陆地)。

输出目录: output/population/
    - <数据文件>  (真实数据: .tif/.nc; 或退化近似 population_uniform_approx.nc)
    - SOURCE.txt  (数据源名称 / URL / 年份 / 分辨率 / 是否退化近似)

运行:
    C:\\Users\\admin\\anaconda3\\python.exe scripts/10_download_population.py
"""
import os
import sys
import time
import importlib.util
import urllib.request
import urllib.error

import numpy as np

# ---- 加载 00_config.py (数字开头模块名不能直接 import) ----
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

POP_DIR = os.path.join(cfg.OUTPUT_DIR, "population")
SOURCE_TXT = os.path.join(POP_DIR, "SOURCE.txt")

# 单文件大小上限 (字节): 60 MB —— 超过即视为"太大", 跳过。
MAX_BYTES = 60 * 1024 * 1024

# ---- 候选真实数据源 (直链). name / url / year / resolution ----
# 说明: SEDAC 现走 NASA Earthdata 认证, 且主机常不可达; WorldPop 全球 1km 太大;
#       GHSL 各产品 (1km/100m/3ss) 均 > 300MB。这些直链保留用于自动探测,
#       任何一个若返回可下且体积 <= MAX_BYTES 则直接采用。
CANDIDATE_SOURCES = [
    {
        "name": "SEDAC GPW v4.11 Population Count (1 degree, GeoTIFF)",
        "url": ("https://sedac.ciesin.columbia.edu/downloads/data/gpw-v4/"
                "gpw-v4-population-count-rev11/"
                "gpw-v4-population-count-rev11_2020_1_deg_tif.zip"),
        "year": 2020,
        "resolution": "1 degree",
        "fname": "gpw_v4_pop_count_2020_1deg.zip",
    },
    {
        "name": "SEDAC GPW v4.11 Population Count (15 arc-min ~0.25 degree, GeoTIFF)",
        "url": ("https://sedac.ciesin.columbia.edu/downloads/data/gpw-v4/"
                "gpw-v4-population-count-rev11/"
                "gpw-v4-population-count-rev11_2020_15_min_tif.zip"),
        "year": 2020,
        "resolution": "15 arc-min (~0.25 degree)",
        "fname": "gpw_v4_pop_count_2020_15min.zip",
    },
    {
        "name": "GHSL GHS-POP R2023A coarse (JRC, GeoTIFF, Mollweide 1km)",
        "url": ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
                "GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_10000/"
                "V1-0/GHS_POP_E2020_GLOBE_R2023A_54009_10000_V1_0.zip"),
        "year": 2020,
        "resolution": "10 km",
        "fname": "ghs_pop_2020_10km.zip",
    },
]

_UA = {"User-Agent": "pah-thyroid/1.0 (research; population grid downloader)"}
_HEAD_TIMEOUT = 25
_GET_TIMEOUT = 120


def _probe(url):
    """HEAD 探测: 返回 (ok, status, content_length_or_None, msg)。"""
    try:
        req = urllib.request.Request(url, headers=_UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=_HEAD_TIMEOUT) as resp:
            status = resp.status
            clen = resp.headers.get("Content-Length")
            clen = int(clen) if clen and clen.isdigit() else None
            return True, status, clen, "ok"
    except urllib.error.HTTPError as e:
        return False, e.code, None, f"HTTPError {e.code}"
    except Exception as e:  # URLError / timeout / DNS 等
        return False, None, None, f"{type(e).__name__}: {e}"


def _download(url, dest):
    """GET 下载到 dest。成功返回实际字节数, 失败抛异常。"""
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_GET_TIMEOUT) as resp, open(dest, "wb") as fh:
        total = 0
        while True:
            chunk = resp.read(1 << 20)  # 1 MB
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
            if total > MAX_BYTES:
                raise RuntimeError(f"下载体积超过上限 {MAX_BYTES} 字节, 中止")
    return total


def try_real_sources():
    """依次探测候选真实数据源。命中(可下且体积合规)则下载并返回其元信息 dict; 否则 None。"""
    print("=== 探测在线真实人口数据源 ===")
    for src in CANDIDATE_SOURCES:
        print(f"\n[探测] {src['name']}")
        print(f"       {src['url']}")
        ok, status, clen, msg = _probe(src["url"])
        size_str = f"{clen/1e6:.1f} MB" if clen else "未知大小"
        print(f"       -> ok={ok} status={status} size={size_str} ({msg})")
        if not ok:
            print("       跳过 (不可达 / 需认证 / 出错)。")
            continue
        if clen is not None and clen > MAX_BYTES:
            print(f"       跳过 (体积 {size_str} 超过上限 {MAX_BYTES/1e6:.0f} MB)。")
            continue
        # 可达且 (未知大小 或 合规大小): 尝试下载
        dest = os.path.join(POP_DIR, src["fname"])
        try:
            print(f"       下载中 -> {dest}")
            got = _download(src["url"], dest)
            print(f"       完成: {got/1e6:.1f} MB")
            src = dict(src)
            src["local_path"] = dest
            src["bytes"] = got
            src["degraded"] = False
            return src
        except Exception as e:
            print(f"       下载失败: {e}")
            if os.path.isfile(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass
            continue
    print("\n所有候选真实数据源均不可用 (不可达 / 需认证 / 体积过大 / 下载失败)。")
    return None


def _reference_grid():
    """读取排放网格坐标 (lat, lon) 作为对齐参考。"""
    import warnings
    import xarray as xr
    ref_path = cfg.compound_nc_path(cfg.TARGET_COMPOUND, 2020)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = xr.open_dataset(ref_path)
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    ds.close()
    return lat, lon


def _coarsen_landmask(mask, factor):
    """把 0.1 度陆地掩膜按整数因子聚合成低分辨率陆地计数网格。
    返回 (coarse_land_fraction, n_lat_c, n_lon_c)。"""
    n_lat, n_lon = mask.shape
    n_lat_c = n_lat // factor
    n_lon_c = n_lon // factor
    land = (mask >= 0).astype(np.float64)
    land = land[: n_lat_c * factor, : n_lon_c * factor]
    # reshape -> (n_lat_c, factor, n_lon_c, factor) 求块均值 = 陆地占比
    frac = land.reshape(n_lat_c, factor, n_lon_c, factor).mean(axis=(1, 3))
    return frac, n_lat_c, n_lon_c


def make_uniform_approx():
    """退化回退: 生成与排放网格对齐的"均匀人口近似" (0.5 度) 栅格。

    ⚠ 这不是真实人口数据。每个陆地网格权重相等 (值=陆地占比), 海洋=0。
    分辨率取 0.5 度 (排放网格 0.1 度的 5 倍聚合), 便于重采样回排放网格。
    """
    import warnings
    import xarray as xr

    print("\n=== 退化回退: 生成均匀人口近似栅格 (0.5 度) ===")
    print("[!] 警告: 这不是真实人口数据, 仅为占位, 每个陆地网格权重相等。")

    mask_path = os.path.join(cfg.CACHE_DIR, "country_mask.npy")
    if not os.path.isfile(mask_path):
        raise FileNotFoundError(
            f"缺少陆地/海洋判定所需的 country_mask 缓存: {mask_path}\n"
            "请先运行 01_exposure_country.py 生成 country_mask.npy。"
        )
    mask = np.load(mask_path)  # (1800, 3600) int32, >=0 即陆地
    print(f"读取 country_mask: shape={mask.shape}, 陆地网格={int((mask>=0).sum()):,}")

    lat, lon = _reference_grid()
    if mask.shape != (len(lat), len(lon)):
        raise ValueError(
            f"country_mask 形状 {mask.shape} 与排放网格 {(len(lat), len(lon))} 不一致"
        )

    factor = 5  # 0.1 度 * 5 = 0.5 度
    frac, n_lat_c, n_lon_c = _coarsen_landmask(mask, factor)

    # 低分辨率坐标 (块中心)。原坐标为块中心 (-89.95..89.95), 步长 0.1。
    lat_c = lat[: n_lat_c * factor].reshape(n_lat_c, factor).mean(axis=1)
    lon_c = lon[: n_lon_c * factor].reshape(n_lon_c, factor).mean(axis=1)

    # "均匀人口近似": 值 = 该低分辨网格的陆地占比 (0..1), 海洋为 0。
    # 归一化使全球总和 = 陆地格点总占比 (方便理解), 权重语义仍为"陆地面积均匀"。
    pop = frac.astype(np.float32)

    ds_out = xr.Dataset(
        data_vars={
            "population": (
                ("lat", "lon"),
                pop,
                {
                    "long_name": "DEGRADED uniform population approximation "
                                 "(land fraction; NOT real population)",
                    "units": "relative_weight",
                    "note": "Each land cell has equal weight (= land fraction of the "
                            "0.5-degree cell); ocean = 0. Placeholder for population "
                            "weighting when real population data was unavailable.",
                    "degraded_approximation": "true",
                },
            )
        },
        coords={
            "lat": ("lat", lat_c.astype(np.float64), {"units": "degrees_north"}),
            "lon": ("lon", lon_c.astype(np.float64), {"units": "degrees_east"}),
        },
        attrs={
            "title": "DEGRADED uniform population approximation (0.5 degree)",
            "warning": "NOT REAL POPULATION. Uniform land-weighted placeholder.",
            "source": "Derived from Natural Earth land mask (country_mask.npy) "
                      "at 0.1deg, aggregated x5 to 0.5deg.",
            "resolution_deg": 0.5,
            "aligned_to": "0.1 degree emission grid (1800x3600), aggregate factor 5",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    out_path = os.path.join(POP_DIR, "population_uniform_approx.nc")
    encoding = {"population": {"zlib": True, "complevel": 4, "dtype": "float32"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds_out.to_netcdf(out_path, encoding=encoding)
    ds_out.close()
    size = os.path.getsize(out_path)
    print(f"已写出: {out_path}  ({size/1e6:.2f} MB, 网格 {n_lat_c}x{n_lon_c})")

    return {
        "name": "DEGRADED uniform land-weighted approximation "
                "(derived from Natural Earth country_mask)",
        "url": "N/A (locally generated; no real population source was reachable)",
        "year": "N/A (static land mask)",
        "resolution": "0.5 degree",
        "local_path": out_path,
        "bytes": size,
        "degraded": True,
    }


def write_source_txt(info):
    lines = [
        "PAH_THYROID_2026 — Population grid (Task 2) SOURCE record",
        "=" * 60,
        f"Generated (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
        f"Data source name : {info['name']}",
        f"URL              : {info['url']}",
        f"Year             : {info['year']}",
        f"Resolution       : {info['resolution']}",
        f"Local file       : {info['local_path']}",
        f"File size        : {info['bytes']/1e6:.2f} MB",
        f"Degraded approx? : {'YES — NOT REAL POPULATION' if info['degraded'] else 'no (real population data)'}",
        "",
    ]
    if info["degraded"]:
        lines += [
            "NOTE:",
            "  This grid is a DEGRADED UNIFORM APPROXIMATION, not real population.",
            "  Each land cell carries equal weight (= land fraction of the cell),",
            "  ocean cells = 0. It was generated because no reachable public source",
            "  provided a small (<=60 MB) low-resolution real population raster:",
            "    - SEDAC GPW v4.11 host was unreachable / requires NASA Earthdata login.",
            "    - WorldPop global 1km mosaic is reachable but ~870 MB (too large).",
            "    - GHSL GHS-POP products are all > 300 MB (too large).",
            "  Land/ocean determined from Natural Earth admin_0 country_mask",
            "  (output/cache/country_mask.npy, cell >= 0 => land), aggregated from",
            "  0.1deg to 0.5deg. Use ONLY as a pipeline placeholder; replace with a",
            "  real population raster before reporting population-weighted results.",
        ]
    with open(SOURCE_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"已写出 SOURCE.txt -> {SOURCE_TXT}")


def main():
    os.makedirs(POP_DIR, exist_ok=True)

    info = try_real_sources()
    if info is None:
        info = make_uniform_approx()

    write_source_txt(info)

    print("\n" + "=" * 60)
    print("完成。汇总:")
    print(f"  数据源      : {info['name']}")
    print(f"  是否退化近似: {'是 (非真实人口)' if info['degraded'] else '否 (真实人口)'}")
    print(f"  分辨率      : {info['resolution']}")
    print(f"  文件        : {info['local_path']}")
    print(f"  SOURCE.txt  : {SOURCE_TXT}")


if __name__ == "__main__":
    main()
