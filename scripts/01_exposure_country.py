"""
01_exposure_country.py — 网格排放 -> 国家级年度暴露聚合 (毒性当量 + 人口加权)

将 0.1 度全球 PAHs 排放网格聚合为国家级年度暴露:
  - SubTask 4.1: 四化合物 (BaP/BbF/BkF/IcdP) 按 TEF 加权逐格逐年合成毒性当量
        BaP_eq[g,t] = Σ_i Emission_i[g,t] × TEF_i   (TEF: BaP=1.0, 其余=0.1)
  - SubTask 4.2: 人口加权聚合到国家级 PW_BaP_eq
        PW_BaP_eq[c,t] = Σ_g (BaP_eq[g,t] × Pop[g]) / Σ_g Pop[g]
        人口网格用最近邻重采样对齐到排放网格 (0.1°);
        优先真实人口网格 population.nc -> pop_weighted=real;
        回退退化均匀近似 population_uniform_approx.nc -> degraded_uniform;
        若某国人口权重和为 0, 回退简单均值 -> simple_mean。
  - SubTask 4.3: 保留单一 BaP 的国家级排放 (供 SEN-04 对照)。

输出: output/country_exposure.csv
      列: iso3, year, bap_eq_sum, bap_eq_pw, bap_only_sum, bap_only_pw,
          n_cells, pop_weight_flag, emission_sum(=bap_eq_sum), emission_mean
缓存: output/cache/country_mask.npy   (1800x3600, int32 国家 id, -1=无国家)
      output/cache/country_ids.csv     (id -> iso3)
      output/cache/pop_weight_0p1.npy  (1800x3600, float64 重采样后人口权重)
"""
import os
import sys
import importlib.util
import warnings

import numpy as np
import pandas as pd
import xarray as xr

# ---- 加载 00_config.py (数字开头模块名不能直接 import) ----
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

import cartopy.io.shapereader as shpreader
from shapely import points as shp_points
from shapely.strtree import STRtree


def _iso3_of(record) -> str:
    """从 Natural Earth 记录取 ISO3; ISO_A3='-99' 时回退 ADM0_A3。"""
    a = record.attributes
    iso = a.get("ISO_A3")
    if not iso or iso == "-99":
        iso = a.get("ADM0_A3")
    return iso


def build_country_mask(lat, lon):
    """构建 (n_lat, n_lon) 国家 id 掩膜, 及 id->iso3 映射。

    使用 shapely 2.x 向量化 STRtree.query(points, predicate='intersects')
    对所有网格中心点一次性做 point-in-polygon 判定 (C 层, 高效)。
    """
    shp = shpreader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries"
    )
    records = list(shpreader.Reader(shp).records())

    geoms = np.array([rec.geometry for rec in records], dtype=object)
    iso3_list = [_iso3_of(rec) for rec in records]
    country_ids = {i: iso3_list[i] for i in range(len(records))}

    tree = STRtree(geoms)

    n_lat, n_lon = len(lat), len(lon)
    print(f"Building country mask over {n_lat}x{n_lon} grid (vectorized) ...")

    # 构建全部网格中心点坐标
    lon2d, lat2d = np.meshgrid(lon.astype(np.float64), lat.astype(np.float64))
    pts = shp_points(lon2d.ravel(), lat2d.ravel())  # (n_lat*n_lon,) point array

    mask_flat = np.full(pts.shape[0], -1, dtype=np.int32)

    # query: 返回 (2, n_pairs) -> [point_index, geom_index]
    pair = tree.query(pts, predicate="intersects")
    pt_idx = pair[0]
    geom_idx = pair[1]
    # 一个点可能落入多个几何(边界重叠); 取首个即可。按 point_index 稳定赋值:
    # 由于后写覆盖先写, 先反转使较小 geom_idx 最后写入不重要, 取任一命中即可。
    mask_flat[pt_idx] = geom_idx.astype(np.int32)

    mask = mask_flat.reshape(n_lat, n_lon)
    print(f"  assigned {int((mask >= 0).sum()):,} / {mask.size:,} cells to a country")
    return mask, country_ids


def load_or_build_mask(lat, lon):
    mask_path = os.path.join(cfg.CACHE_DIR, "country_mask.npy")
    ids_path = os.path.join(cfg.CACHE_DIR, "country_ids.csv")
    if os.path.isfile(mask_path) and os.path.isfile(ids_path):
        print(f"Loading cached mask: {mask_path}")
        mask = np.load(mask_path)
        ids_df = pd.read_csv(ids_path)
        country_ids = dict(zip(ids_df["id"].astype(int), ids_df["iso3"]))
        if mask.shape == (len(lat), len(lon)):
            return mask, country_ids
        print("  cached mask shape mismatch, rebuilding ...")

    mask, country_ids = build_country_mask(lat, lon)
    np.save(mask_path, mask)
    pd.DataFrame(
        {"id": list(country_ids.keys()), "iso3": list(country_ids.values())}
    ).to_csv(ids_path, index=False)
    print(f"Saved mask -> {mask_path}")
    return mask, country_ids


def load_bap_eq_grid(year, lat, lon):
    """SubTask 4.1: 合成毒性当量网格 BaP_eq[g] 与单一 BaP 网格。

    BaP_eq[g] = Σ_i Emission_i[g] × TEF_i  (四化合物 BaP/BbF/BkF/IcdP)。
    返回 (bap_eq, bap_only)，二者均为 (n_lat, n_lon) float64 (NaN->0)。
    若某化合物某年 nc 缺失, 该化合物贡献为 0 并打印告警。
    """
    n_lat, n_lon = len(lat), len(lon)
    bap_eq = np.zeros((n_lat, n_lon), dtype=np.float64)
    bap_only = None
    for compound, meta in cfg.COMPOUNDS.items():
        nc_path = cfg.compound_nc_path(compound, year)
        if not os.path.isfile(nc_path):
            print(f"    [warn] missing {compound} {year}: {os.path.basename(nc_path)}")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = xr.open_dataset(nc_path)
            emis = np.nan_to_num(ds["emissions"].values.astype(np.float64), nan=0.0)
            ds.close()
        bap_eq += emis * float(meta["tef"])
        if compound == "BaP":
            bap_only = emis
    if bap_only is None:
        bap_only = np.zeros((n_lat, n_lon), dtype=np.float64)
    return bap_eq, bap_only


def load_or_build_pop_weight(lat, lon):
    """SubTask 4.2: 载入人口网格并最近邻重采样到排放网格 (0.1°)。

    人口网格 (变量 'population') 用 xarray reindex(method='nearest')
    对齐到排放网格 lat/lon。结果 (n_lat, n_lon) float64 缓存到
    output/cache/pop_weight_0p1.npy。
    返回 (pop_weight, flag_str); flag_str 为 'real' (真实人口网格) 或
    'degraded_uniform' (退化均匀近似回退)。
    """
    cache_path = os.path.join(cfg.CACHE_DIR, "pop_weight_0p1.npy")
    n_lat, n_lon = len(lat), len(lon)

    pop_nc = cfg.population_nc_path()
    is_degraded = os.path.basename(pop_nc).startswith("population_uniform_approx")
    flag = "degraded_uniform" if is_degraded else "real"

    if os.path.isfile(cache_path):
        pop_w = np.load(cache_path)
        if pop_w.shape == (n_lat, n_lon):
            print(f"Loading cached pop weight: {cache_path}  (flag={flag})")
            return pop_w, flag
        print("  cached pop weight shape mismatch, rebuilding ...")

    if not os.path.isfile(pop_nc):
        raise FileNotFoundError(f"population nc not found: {pop_nc}")

    print(f"Resampling population grid (nearest) -> 0.1 deg: {os.path.basename(pop_nc)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pds = xr.open_dataset(pop_nc)
        # 找人口变量 (优先 'population')
        var = "population" if "population" in pds.data_vars else list(pds.data_vars)[0]
        pop_da = pds[var]
        # 最近邻重采样到排放网格坐标
        pop_re = pop_da.reindex(lat=lat, lon=lon, method="nearest")
        pop_w = np.nan_to_num(pop_re.values.astype(np.float64), nan=0.0)
        pds.close()

    np.save(cache_path, pop_w)
    print(f"  saved pop weight -> {cache_path}  (flag={flag}, "
          f"nonzero cells={int((pop_w > 0).sum()):,})")
    return pop_w, flag


def aggregate_year(grid, mask, n_countries):
    """按国家 id 聚合网格值 sum / count (简单求和)。"""
    flat_mask = mask.ravel()
    flat_vals = np.nan_to_num(grid.ravel().astype(np.float64), nan=0.0)

    valid = flat_mask >= 0
    ids = flat_mask[valid]
    vals = flat_vals[valid]

    val_sum = np.bincount(ids, weights=vals, minlength=n_countries)
    cell_cnt = np.bincount(ids, minlength=n_countries)
    return val_sum, cell_cnt


def aggregate_pop_weighted(grid, mask, pop_w, n_countries):
    """SubTask 4.2: 人口加权聚合。

    PW[c] = Σ_g (grid[g] × pop_w[g]) / Σ_g pop_w[g]  (对属于国家 c 的网格)。
    返回 (pw_value, pop_sum); pop_sum==0 的国家 pw_value 为 NaN (由调用方回退)。
    """
    flat_mask = mask.ravel()
    flat_vals = np.nan_to_num(grid.ravel().astype(np.float64), nan=0.0)
    flat_pop = np.nan_to_num(pop_w.ravel().astype(np.float64), nan=0.0)

    valid = flat_mask >= 0
    ids = flat_mask[valid]
    vals = flat_vals[valid]
    pop = flat_pop[valid]

    num = np.bincount(ids, weights=vals * pop, minlength=n_countries)
    den = np.bincount(ids, weights=pop, minlength=n_countries)
    with np.errstate(divide="ignore", invalid="ignore"):
        pw = np.where(den > 0, num / den, np.nan)
    return pw, den


def main():
    cfg.ensure_dirs()

    # 用一个存在的年份读取坐标 (以 BaP 为参考)
    ref_path = cfg.compound_nc_path("BaP", 2020)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = xr.open_dataset(ref_path)
    lat = ds["lat"].values
    lon = ds["lon"].values
    ds.close()

    mask, country_ids = load_or_build_mask(lat, lon)
    n_countries = max(country_ids.keys()) + 1

    # 人口权重 (静态, 重采样一次并缓存)
    pop_w, pop_flag = load_or_build_pop_weight(lat, lon)

    rows = []
    for year in cfg.EXPOSURE_YEARS:
        bap_eq, bap_only = load_bap_eq_grid(year, lat, lon)

        # 简单求和 (毒性当量 + 单一 BaP)
        eq_sum, cell_cnt = aggregate_year(bap_eq, mask, n_countries)
        only_sum, _ = aggregate_year(bap_only, mask, n_countries)

        # 人口加权 (毒性当量 + 单一 BaP)
        eq_pw, pop_den = aggregate_pop_weighted(bap_eq, mask, pop_w, n_countries)
        only_pw, _ = aggregate_pop_weighted(bap_only, mask, pop_w, n_countries)

        for cid in range(n_countries):
            iso3 = country_ids.get(cid)
            if not iso3 or cell_cnt[cid] == 0:
                continue
            ncell = int(cell_cnt[cid])
            # 人口权重和为 0 -> 回退简单均值 (emission_mean 逻辑)
            if pop_den[cid] > 0 and np.isfinite(eq_pw[cid]):
                bap_eq_pw = float(eq_pw[cid])
                bap_only_pw = float(only_pw[cid]) if np.isfinite(only_pw[cid]) else eq_sum[cid] / ncell
                flag = pop_flag
            else:
                bap_eq_pw = eq_sum[cid] / ncell
                bap_only_pw = only_sum[cid] / ncell
                flag = "simple_mean"
            rows.append({
                "iso3": iso3,
                "year": year,
                "bap_eq_sum": float(eq_sum[cid]),
                "bap_eq_pw": bap_eq_pw,
                "bap_only_sum": float(only_sum[cid]),
                "bap_only_pw": bap_only_pw,
                "n_cells": ncell,
                "pop_weight_flag": flag,
                # 中间量 (供合并时正确重算均值/加权)
                "_eq_num": bap_eq_pw * pop_den[cid] if flag != "simple_mean" else np.nan,
                "_only_num": bap_only_pw * pop_den[cid] if flag != "simple_mean" else np.nan,
                "_pop_den": float(pop_den[cid]),
            })
        print(f"  aggregated {year}: BaP_eq + BaP_only, sum & pop-weighted")

    df = pd.DataFrame(rows)

    # 同一 iso3 可能对应多条记录 (Natural Earth 拆分); 合并到 iso3-year。
    # 求和列直接相加; 人口加权需以人口权重和为权重重新合成。
    def _combine(g):
        n_cells = int(g["n_cells"].sum())
        eq_sum = float(g["bap_eq_sum"].sum())
        only_sum = float(g["bap_only_sum"].sum())
        pop_den = float(g["_pop_den"].sum())
        # 若有任一子记录使用真实人口加权 (pop_den>0), 用加权合成; 否则简单均值。
        eq_num = float(np.nansum(g["_eq_num"].values))
        only_num = float(np.nansum(g["_only_num"].values))
        if pop_den > 0 and np.isfinite(eq_num):
            eq_pw = eq_num / pop_den
            only_pw = only_num / pop_den if np.isfinite(only_num) else eq_sum / max(n_cells, 1)
            # flag: 若该组任一为 degraded_uniform 则标 degraded_uniform
            flags = set(g["pop_weight_flag"].values)
            flag = "degraded_uniform" if "degraded_uniform" in flags else next(iter(flags))
        else:
            eq_pw = eq_sum / max(n_cells, 1)
            only_pw = only_sum / max(n_cells, 1)
            flag = "simple_mean"
        return pd.Series({
            "bap_eq_sum": eq_sum,
            "bap_eq_pw": eq_pw,
            "bap_only_sum": only_sum,
            "bap_only_pw": only_pw,
            "n_cells": n_cells,
            "pop_weight_flag": flag,
        })

    df = (
        df.groupby(["iso3", "year"], as_index=False)
        .apply(_combine, include_groups=False)
        .reset_index(drop=True)
    )

    # 向后兼容下游脚本: emission_sum 指向 bap_eq_sum (主暴露求和); emission_mean 保留。
    df["emission_sum"] = df["bap_eq_sum"]
    df["emission_mean"] = df["bap_eq_sum"] / df["n_cells"].clip(lower=1)

    # 列顺序
    cols = ["iso3", "year", "bap_eq_sum", "bap_eq_pw", "bap_only_sum", "bap_only_pw",
            "n_cells", "pop_weight_flag", "emission_sum", "emission_mean"]
    df = df[cols].sort_values(["iso3", "year"]).reset_index(drop=True)

    out_path = os.path.join(cfg.OUTPUT_DIR, "country_exposure.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}  ({len(df)} rows, {df['iso3'].nunique()} countries)")
    desc = ("degraded uniform approximation"
            if pop_flag == "degraded_uniform" else "real population grid")
    print(f"  pop_weighted={pop_flag}  (population grid: {desc})")
    print(f"  pop_weight_flag value counts:\n{df['pop_weight_flag'].value_counts().to_string()}")

    # 抽查 CHN/USA/IND 2020
    for iso in ["CHN", "USA", "IND"]:
        sub = df[(df["iso3"] == iso) & (df["year"] == 2020)]
        if not sub.empty:
            r = sub.iloc[0]
            print(f"  {iso} 2020: bap_eq_sum={r['bap_eq_sum']:.1f} t, "
                  f"bap_eq_pw={r['bap_eq_pw']:.6f}, "
                  f"bap_only_sum={r['bap_only_sum']:.1f} t, "
                  f"bap_only_pw={r['bap_only_pw']:.6f}, "
                  f"cells={r['n_cells']}, flag={r['pop_weight_flag']}")


if __name__ == "__main__":
    main()
