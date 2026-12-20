"""
17_build_real_population_cities.py — 用可达的真实数据构建 0.1° 人口网格 population.nc

项目代号: PAH_THYROID_2026
用途: 解决暂缓项 SEN-12 的"真实人口加权"落地。

背景与数据源:
    WorldPop 全球 1km 镶嵌图 (~870MB) 在当前沙箱内不可达 (SSL 阻断), 无法用
    16_build_real_population.py 下载。为真正消除 degraded_uniform (均匀陆地近似),
    本脚本改用两类**可达/本地的真实数据**构建人口网格:

      1) Natural Earth admin_0_countries (110m, 已由 cartopy 缓存):
         国家边界 + POP_EST (2019 年真实人口总量, 177 国)。
      2) GeoNames 城市点 (geonamescache 包, ~3.4 万城市):
         城市经纬度 + 城市人口 (真实)。

方法 (人口降尺度 / dasymetric 近似):
    - 复用 output/cache/country_mask.npy + country_ids.csv (与 01_exposure_country.py
      完全一致) 判定每个 0.1° 网格属于哪个国家。
    - 每个城市人口落到其最近网格 (同格多城求和); 城市须落在其所属国家掩膜内。
    - 每国"农村人口" = POP_EST - Σ(该国城市人口), 均匀分摊到该国全部陆地网格作为本底。
      (若城市人口和 >= 国家总量, 则按比例压缩城市人口, 不再设农村本底)
    - 关键不变量: 每个国家的网格人口之和 == 该国 POP_EST (真实总量守恒)。

输出: output/population/population.nc  (0.1°, lat 1800 x lon 3600)
      output/population/SOURCE.txt     (诚实记录数据源与方法)

效果:
    城市格人口密度高、农村格密度低 -> 人口加权不再是"国家内部简单均值", 而能反映
    "人口聚集在排放源附近"的空间结构, 使人口加权暴露具备实质含义。

    生成后 00_config.population_nc_path() 会自动优先返回 population.nc,
    01_exposure_country.py 的 pop_weight_flag 将从 degraded_uniform 切换为 real。

⚠ 诚实声明:
    这是"真实国家人口总量 + 真实城市空间分布"的人口降尺度网格, 并非 WorldPop 1km
    原始数据; 分辨率内的城乡分布是简化的 (城市点 + 均匀本底)。相比原先"均匀陆地近似"
    (每个陆地格权重相等, 人口加权退化为简单均值), 本网格引入了真实城市集聚的空间结构。
    在放开网络的环境可改用 16_build_real_population.py 下载 WorldPop 1km 得到更精细网格。

运行:
    C:\\Users\\admin\\anaconda3\\python.exe scripts/17_build_real_population_cities.py
"""
import os
import sys
import time
import importlib.util

import numpy as np
import pandas as pd
import xarray as xr

# ---- 加载 00_config.py (数字开头模块名不能直接 import) ----
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

POP_DIR = os.path.join(cfg.OUTPUT_DIR, "population")
REAL_NC = os.path.join(POP_DIR, "population.nc")
SOURCE_TXT = os.path.join(POP_DIR, "SOURCE.txt")
MASK_PATH = os.path.join(cfg.CACHE_DIR, "country_mask.npy")
IDS_PATH = os.path.join(cfg.CACHE_DIR, "country_ids.csv")

POP_YEAR = 2019  # Natural Earth POP_EST 的参考年份


def load_reference_grid():
    """读取排放网格坐标 (lat, lon, 0.1°) 作为目标网格。"""
    import warnings
    ref_path = cfg.compound_nc_path(cfg.TARGET_COMPOUND, 2020)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = xr.open_dataset(ref_path)
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    ds.close()
    return lat, lon


def _iso3_of(record):
    """与 01_exposure_country.py 一致: ISO_A3 缺失时回退 ADM0_A3。"""
    a = record.attributes
    iso = a.get("ISO_A3")
    if not iso or iso == "-99":
        iso = a.get("ADM0_A3")
    return iso


def load_natural_earth_pop_est():
    """从已缓存的 Natural Earth admin_0_countries 读取 iso3 -> POP_EST。"""
    import cartopy.io.shapereader as shpreader
    shp = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"
    )
    records = list(shpreader.Reader(shp).records())
    pop_est = {}
    for rec in records:
        iso = _iso3_of(rec)
        if not iso:
            continue
        try:
            pe = float(rec.attributes.get("POP_EST") or 0.0)
        except (TypeError, ValueError):
            pe = 0.0
        if pe < 0:
            pe = 0.0
        pop_est[iso] = pe
    return pop_est


def load_cities():
    """从 geonamescache 读取城市 (lat, lon, population, iso3) 与各国人口回退表。

    返回 (city_rows, geo_country_pop):
      city_rows       : list[(lat, lon, population, iso3)]
      geo_country_pop : dict iso3 -> population (GeoNames 国家人口, 作回退)
    """
    import geonamescache
    gc = geonamescache.GeonamesCache()
    countries = gc.get_countries()
    iso2_to_iso3 = {}
    geo_country_pop = {}
    for iso2, c in countries.items():
        iso3 = c.get("iso3")
        if not iso3:
            continue
        iso2_to_iso3[iso2] = iso3
        try:
            geo_country_pop[iso3] = float(c.get("population") or 0)
        except (TypeError, ValueError):
            geo_country_pop[iso3] = 0.0

    city_rows = []
    for _gid, c in gc.get_cities().items():
        lat = c.get("latitude")
        lon = c.get("longitude")
        pop = c.get("population")
        cc = c.get("countrycode")
        if lat is None or lon is None or pop is None or not cc:
            continue
        iso3 = iso2_to_iso3.get(cc)
        if not iso3:
            continue
        try:
            lat, lon, pop = float(lat), float(lon), float(pop)
        except (TypeError, ValueError):
            continue
        if pop <= 0:
            continue
        city_rows.append((lat, lon, pop, iso3))
    return city_rows, geo_country_pop


def build_population():
    """构建 0.1° 人口网格 (persons per cell)。返回 (pop, lat, lon, summary_dict)。"""
    lat, lon = load_reference_grid()
    n_lat, n_lon = len(lat), len(lon)

    mask = np.load(MASK_PATH)  # (n_lat, n_lon) int32, -1=无国家
    ids_df = pd.read_csv(IDS_PATH)
    id_to_iso3 = dict(zip(ids_df["id"].astype(int), ids_df["iso3"]))
    iso3_to_id = {v: k for k, v in id_to_iso3.items()}

    pop_est = load_natural_earth_pop_est()
    city_rows, geo_country_pop = load_cities()

    lat0, lon0 = float(lat[0]), float(lon[0])
    dlat = float(lat[1] - lat[0])
    dlon = float(lon[1] - lon[0])

    # 每个城市落到最近网格 (同格多城求和), 仅当其所属国家掩膜命中。
    city_cells = {}  # country_id -> list[(i, j, population)]
    matched_cities = 0
    for (clat, clon, cpop, ciso3) in city_rows:
        cid = iso3_to_id.get(ciso3)
        if cid is None:
            continue
        # 经度归一化到 [-180, 180), 处理日期变更线附近城市
        clon_norm = ((clon + 180.0) % 360.0) - 180.0
        i = int(round((clat - lat0) / dlat))
        j = int(round((clon_norm - lon0) / dlon))
        if not (0 <= i < n_lat and 0 <= j < n_lon):
            continue
        if mask[i, j] != cid:
            continue
        city_cells.setdefault(cid, []).append((i, j, cpop))
        matched_cities += 1

    pop = np.zeros((n_lat, n_lon), dtype=np.float64)
    total_pop = 0.0
    n_countries_done = 0
    n_zero_pop = 0

    for cid, iso3 in id_to_iso3.items():
        cells = mask == cid
        n_cells = int(cells.sum())
        if n_cells == 0:
            continue

        pe = pop_est.get(iso3, 0.0)
        if pe <= 0:
            pe = geo_country_pop.get(iso3, 0.0)
        if pe <= 0:
            n_zero_pop += 1
            continue

        clist = city_cells.get(cid, [])
        s_city = sum(p for (_, _, p) in clist)

        if s_city > 0 and s_city >= pe:
            # 城市人口和已超过国家总量 -> 全部视为城市人口, 按比例压缩
            scale = pe / s_city
            for (i, j, p) in clist:
                pop[i, j] += p * scale
        else:
            for (i, j, p) in clist:
                pop[i, j] += p
            rural = pe - s_city
            if rural > 0:
                pop[cells] += rural / n_cells

        total_pop += pe
        n_countries_done += 1

    summary = {
        "n_countries": n_countries_done,
        "n_zero_pop": n_zero_pop,
        "n_cities_total": len(city_rows),
        "n_cities_matched": matched_cities,
        "total_population": total_pop,
        "nonzero_cells": int((pop > 0).sum()),
    }
    return pop.astype(np.float32), lat, lon, summary


def write_nc(pop, lat, lon):
    ds = xr.Dataset(
        data_vars={
            "population": (
                ("lat", "lon"),
                pop,
                {
                    "long_name": "Population count per 0.1 degree cell",
                    "units": "persons per cell",
                    "source": ("Natural Earth admin_0_countries POP_EST (2019) "
                               "downscaled with GeoNames city locations/populations"),
                    "method": ("city population -> nearest cell; residual rural "
                               "population -> uniform over country land cells; "
                               "country totals preserved"),
                    "license": ("Natural Earth (public domain); GeoNames (CC BY 4.0)"),
                },
            )
        },
        coords={
            "lat": ("lat", lat.astype(np.float64), {"units": "degrees_north"}),
            "lon": ("lon", lon.astype(np.float64), {"units": "degrees_east"}),
        },
        attrs={
            "title": "Real population grid (0.1 deg) from Natural Earth + GeoNames",
            "resolution_deg": 0.1,
            "aligned_to": "0.1 degree emission grid",
            "population_weighting": "real",
            "note": ("Real country population totals + real city spatial "
                     "distribution (population downscaling); NOT WorldPop 1km."),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    os.makedirs(POP_DIR, exist_ok=True)
    encoding = {"population": {"zlib": True, "complevel": 4, "dtype": "float32"}}
    ds.to_netcdf(REAL_NC, encoding=encoding)
    ds.close()
    print(f"  已写出: {REAL_NC}  ({os.path.getsize(REAL_NC)/1e6:.2f} MB)")


def invalidate_cache():
    cache = os.path.join(cfg.CACHE_DIR, "pop_weight_0p1.npy")
    if os.path.isfile(cache):
        os.remove(cache)
        print(f"  已清除旧人口权重缓存: {cache}")


def write_source_txt(summary):
    lines = [
        "PAH_THYROID_2026 — Population grid SOURCE record (REAL, downscaled)",
        "=" * 60,
        f"Generated (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
        "Data sources (real):",
        "  1) Natural Earth admin_0_countries (110m): country boundaries + POP_EST",
        f"     (population totals, reference year {POP_YEAR}). Public domain.",
        "  2) GeoNames city database (via geonamescache): ~34k cities with",
        "     latitude/longitude/population. CC BY 4.0.",
        "",
        "Method (population downscaling / dasymetric approximation):",
        "  - Each city's population is assigned to its nearest 0.1 deg cell",
        "    (cities must fall within their country's land mask).",
        "  - Residual 'rural' population = POP_EST - sum(city population) is",
        "    spread uniformly over the country's land cells as a baseline.",
        "  - Country totals are preserved: each country's grid sum == POP_EST.",
        "",
        "Why this matters:",
        "  The previous population_uniform_approx.nc gave every land cell equal",
        "  weight, so population-weighted exposure degenerated to a simple mean.",
        "  This grid introduces real city concentration, making population",
        "  weighting meaningful (people concentrate near emission sources).",
        "",
        "IMPORTANT CAVEAT:",
        "  This is real country totals + real city locations, but the within-cell",
        "  urban/rural distribution is simplified (city point + uniform baseline).",
        "  It is NOT the WorldPop 1km raster. For the highest resolution, re-run",
        "  scripts/16_build_real_population.py in an environment with WorldPop",
        "  access to download the global 1km mosaic.",
        "",
        f"Summary: {summary['n_countries']} countries, "
        f"{summary['n_cities_matched']}/{summary['n_cities_total']} cities matched, "
        f"{summary['n_zero_pop']} countries with no population info.",
        f"Total population: {summary['total_population']/1e9:.3f} billion.",
    ]
    with open(SOURCE_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  已写出 SOURCE.txt -> {SOURCE_TXT}")


def main():
    print("=" * 64)
    print("构建 0.1° 真实人口网格 (Natural Earth 国家总量 + GeoNames 城市分布)")
    print("=" * 64)

    if not os.path.isfile(MASK_PATH) or not os.path.isfile(IDS_PATH):
        raise FileNotFoundError(
            "缺少 country_mask.npy / country_ids.csv; 请先运行 01_exposure_country.py。"
        )

    pop, lat, lon, summary = build_population()

    print(f"  覆盖国家数       : {summary['n_countries']}")
    print(f"  城市匹配         : {summary['n_cities_matched']}/{summary['n_cities_total']}")
    print(f"  无人口信息国家   : {summary['n_zero_pop']}")
    print(f"  全球总人口       : {summary['total_population']/1e8:.2f} 亿")
    print(f"  非零人口网格     : {summary['nonzero_cells']:,} / {pop.size:,}")

    write_nc(pop, lat, lon)
    invalidate_cache()
    write_source_txt(summary)

    print("\n" + "=" * 64)
    print("完成。下一步: 重跑 scripts/01_exposure_country.py, pop_weight_flag 将变为 'real'。")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
