"""
34_total_clbr_crosssection.py — 2018 全球 Total Cl/Br-PAHs 国家级横截面模块

协议: Total_ClBrPAHs_全球横截面新增分析_Protocol.pdf (仅此协议, 不影响原有普通 PAHs 主分析)

核心原则:
  - Total Cl/Br-PAHs 作为**整体**暴露指标分析, 不再拆分 ClPAHs / BrPAHs。
  - 只有 2018 单年国家级数据 -> 只做横截面, **不构造 lag10-15**。
  - 主暴露 = Total_ClBr_percapita = Total_ClBrPAHs_2018 / Population_2018,
    主模型使用 log2(Total_ClBr_percapita + eps)。
  - 不以"找到正相关"为目标, 结果按实际报告。
  - 不使用 ML/SHAP (由原有普通 PAHs Figure 2 承担)。

与旧探索脚本 31_clbr_crosssection_analysis.py 的差异 (该脚本保留不改):
  - 31 拆分 ClPAHs / BrPAHs 分别建模; 本模块以 Total Cl/Br-PAHs 为**整体**单一暴露。
  - 31 未做 continent 固定效应、UHC/income 分层、emission-density 敏感性; 本模块按协议补齐。
  - 31 均为探索性输出; 本模块按 PDF 交付固定命名的主模型/地区/RCS/分层/敏感性文件与两张出版图。

数据来源:
  排放:     output/clbr_emissions_country.csv  (Yueyao Yang et al., 2025, 基准=2018)
  结局:     output/asir_country.csv            (2018 ASIR, female / male)
  协变量:   output/worldbank_covariates.csv    (2018 log_gdp / urban_pct / pm25 / overweight_rate)
            output/who_uhc.csv                 (2018 uhc_index)
  人口/面积: Natural Earth 110m admin_0_countries (POP_EST, 几何面积回退)
             World Bank AG.LND.TOTL.K2 (2018 土地面积, km^2, 首选 / 仅用于 emission-density 敏感性)

输出 (全部交付文件):
  output/clbr_land_area.csv                              [World Bank 土地面积, Spec 新增]
  output/total_clbr_master_2018.csv
  output/total_clbr_primary_models.csv
  output/total_clbr_rcs_results.csv
  output/total_clbr_rcs_curves.csv                       [RCS 曲线网格 + rug, Spec 新增]
  output/total_clbr_region_results.csv
  output/total_clbr_uhc_income_results.csv
  output/total_clbr_sensitivity_results.csv
  output/tables/table_total_clbr_supplementary.csv       [Spec 新增汇总表]
  output/figures/Figure1_Total_ClBrPAHs_map.pdf|png
  output/figures/Supplementary_Figure_Total_ClBrPAHs_crosssection.pdf|png
"""
import os
import importlib.util

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_BASE = os.path.dirname(os.path.abspath(__file__))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cfg = _load_module("cfg", os.path.join(_BASE, "00_config.py"))
fe07 = _load_module("fe07", os.path.join(_BASE, "07_fe_adjusted.py"))       # rcs_basis
sens13 = _load_module("sens13", os.path.join(_BASE, "13_sensitivity.py"))   # CONTINENT_MAP / continent_of
CONTINENT_MAP = dict(sens13.CONTINENT_MAP)

OUT = cfg.OUTPUT_DIR
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

YEAR = 2018
EPS = 1e-4                       # log2(Total_ClBr_percapita + EPS)
SMALL_COUNTRY_POP = 1_000_000    # SEN: 排除人口 < 100 万
KNOT_Q = list(cfg.RCS_KNOT_QUANTILES)   # (0.05, 0.35, 0.65, 0.95)

# 核心 / 扩展协变量 (2018 当期, 无滞后窗口)
CORE_COVS = ["log_gdp", "urban_pct", "pm25"]
EXT_COVS = ["uhc_index", "overweight_rate"]
ALL_COVS = CORE_COVS + EXT_COVS

# 大洲映射: 协议 region 列表为 Africa/Asia/Europe/North America/Latin America/Oceania
_REGION_OVERRIDE = {"NorthAmerica": "Latin America", "SouthAmerica": "Latin America"}
NORTH_AMERICA_ONLY = {"CAN", "USA"}   # 仅美/加算 "North America", 其余美洲并入 "Latin America"


def region_of(iso3):
    base = CONTINENT_MAP.get(iso3, "Other")
    if base == "NorthAmerica":
        return "North America" if iso3 in NORTH_AMERICA_ONLY else "Latin America"
    if base == "SouthAmerica":
        return "Latin America"
    return base


# =========================================================================== #
# Natural Earth: POP_EST / 面积 / CONTINENT / INCOME_GRP (一次读取)
# =========================================================================== #
SHP_PATH = (r"C:\Users\admin\.local\share\cartopy\shapefiles\natural_earth\cultural"
            r"\ne_110m_admin_0_countries.shp")


def _iso3_of(rec):
    a = rec.attributes
    iso = a.get("ISO_A3")
    if not iso or iso == "-99":
        iso = a.get("ADM0_A3")
    return iso


def load_ne():
    """返回 dict: iso3 -> {pop_est, area_km2, continent, income_grp, name}。"""
    from cartopy.io import shapereader
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform

    reader = shapereader.Reader(SHP_PATH)
    trans = Transformer.from_crs("EPSG:4326", "+proj=moll +datum=WGS84", always_xy=True)
    out = {}
    for rec in reader.records():
        iso = _iso3_of(rec)
        if not iso:
            continue
        geom = rec.geometry
        area_km2 = np.nan
        if geom is not None and not geom.is_empty:
            try:
                area_km2 = shp_transform(trans.transform, geom).area / 1e6
            except Exception:  # noqa: BLE001
                area_km2 = np.nan
        try:
            pop = float(rec.attributes.get("POP_EST") or 0.0)
        except (TypeError, ValueError):
            pop = np.nan
        if pop < 0:
            pop = np.nan
        out[iso] = {
            "pop_est": pop,
            "area_km2": area_km2,
            "continent": rec.attributes.get("CONTINENT"),
            "income_grp": rec.attributes.get("INCOME_GRP"),
            "name": rec.attributes.get("NAME"),
        }
    return out


# =========================================================================== #
# World Bank land area (2018): AG.LND.TOTL.K2 (km^2)  -> output/clbr_land_area.csv
# =========================================================================== #
def load_land_area_wb():
    """World Bank 指标 AG.LND.TOTL.K2 (2018 土地面积, km^2)。

    优先读取缓存 output/clbr_land_area.csv; 否则从 WB API 抓取。
    用 pycountry (alpha_3) 过滤掉 WB 的聚合区代码 (如 AFE/EMU/WLD 等), 确保仅保留国家。
    失败时返回空表, 由 build_master 回退到 Natural Earth 几何面积。
    """
    cache = os.path.join(OUT, "clbr_land_area.csv")
    if os.path.isfile(cache):
        return pd.read_csv(cache, encoding="utf-8-sig")

    import json
    import time
    import urllib.error
    import urllib.request

    import pycountry as pc
    iso3_py = {c.alpha_3 for c in pc.countries}

    ind = "AG.LND.TOTL.K2"
    url = (f"https://api.worldbank.org/v2/country/all/indicator/{ind}"
           f"?format=json&per_page=20000&date={YEAR}:{YEAR}")
    last_err = None
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pah-thyroid/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, list) or len(payload) < 2:
                raise ValueError("unexpected response structure")
            rows = payload[1] or []
            recs = []
            for r in rows:
                cid = (r.get("countryiso3code") or "").strip().upper()
                val = r.get("value")
                if not cid or len(cid) != 3 or cid not in iso3_py:
                    continue  # 跳过非国家 / 聚合区代码
                recs.append({"iso3": cid, "land_area_km2": (float(val) if val is not None else np.nan)})
            df = pd.DataFrame(recs).drop_duplicates("iso3")
            df.to_csv(cache, index=False, encoding="utf-8-sig")
            print(f"  [land_area] WB {ind} 2018: {len(df)} countries -> clbr_land_area.csv")
            return df
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            print(f"  [land_area] WB fetch failed ({attempt}/4): {e}; retrying...")
            time.sleep(2)
    print(f"  [land_area] WARNING: WB fetch failed: {last_err}; fall back to Natural Earth geometry")
    return pd.DataFrame(columns=["iso3", "land_area_km2"])


# =========================================================================== #
# 2018 master table
# =========================================================================== #
def build_master():
    em = pd.read_csv(os.path.join(OUT, "clbr_emissions_country.csv"), encoding="utf-8-sig")
    # 修正 COTE DA -> CIV (源文件名被截断, 对应 Côte d'Ivoire)
    em.loc[em["country"].str.upper().str.strip().eq("COTE DA"), "iso3"] = "CIV"
    em = em.drop_duplicates("iso3").copy()
    em["clbr_total_kg"] = pd.to_numeric(em["clbr_total_kg"], errors="coerce")
    em["clbr_percap_g"] = pd.to_numeric(em["clbr_percap_g"], errors="coerce")

    # 人口: 由来源口径反推 (Total_ClBr_percapita = Total_ClBrPAHs_2018 / Population_2018)
    # 总量单位 kg, 人均单位 g/cap -> 人口 = 总量*1000 / 人均
    em["population_2018"] = em["clbr_total_kg"] * 1000.0 / em["clbr_percap_g"].replace(0, np.nan)

    # ASIR 2018 wide (female / male)
    asir = pd.read_csv(os.path.join(OUT, "asir_country.csv"), encoding="utf-8-sig")
    a18 = asir[asir["year"] == YEAR][["iso3", "sex", "asir"]]
    a18 = a18.pivot_table(index="iso3", columns="sex", values="asir", aggfunc="first").reset_index()
    a18.columns = ["iso3", "asir_female", "asir_male"]

    # World Bank 2018 当期
    wb = pd.read_csv(os.path.join(OUT, "worldbank_covariates.csv"), encoding="utf-8-sig")
    wb18 = wb[wb["year"] == YEAR][
        ["iso3", "log_gdp", "urban_pct", "pm25", "overweight_rate", "smoking_rate"]
    ].drop_duplicates("iso3")

    # UHC 2018
    uhc = pd.read_csv(os.path.join(OUT, "who_uhc.csv"), encoding="utf-8-sig")
    u18 = uhc[uhc["year"] == YEAR][["iso3", "uhc_index"]].drop_duplicates("iso3")

    # Natural Earth 人口 / 面积 / continent / income
    ne = load_ne()
    ne_rows = [
        {"iso3": k, "pop_est_ne": v["pop_est"], "land_area_km2": v["area_km2"],
         "continent": v["continent"], "income_grp": v["income_grp"]}
        for k, v in ne.items()
    ]
    ne_df = pd.DataFrame(ne_rows)

    df = em[["iso3", "country", "clbr_total_kg", "clbr_percap_g", "population_2018"]]
    df = df.merge(a18, on="iso3", how="left")
    df = df.merge(wb18, on="iso3", how="left")
    df = df.merge(u18, on="iso3", how="left")
    df = df.merge(ne_df, on="iso3", how="left")

    # 土地面积: 首选 World Bank (AG.LND.TOTL.K2, 2018), 缺失回退 Natural Earth 几何面积
    wb_land = load_land_area_wb()
    if len(wb_land):
        matched = df["iso3"].isin(wb_land["iso3"]).sum()
        df = df.merge(wb_land.rename(columns={"land_area_km2": "land_area_km2_wb"}),
                      on="iso3", how="left")
        df["land_area_km2"] = df["land_area_km2_wb"].fillna(df["land_area_km2"])
        df = df.drop(columns=["land_area_km2_wb"])
        unmatched = df[df["land_area_km2"].isna()]["iso3"].tolist()
        print(f"  [land_area] WB matched {matched}/{len(df)} countries "
              f"(unmatched: {len(unmatched)})")
        if unmatched:
            print(f"  [land_area]   no land area (fallback missing): {unmatched}")

    # 有效人口: 优先用 NE POP_EST, 缺失时用来源反推人口 (用于排除小国/密度)
    df["pop_effective"] = df["pop_est_ne"].fillna(df["population_2018"])

    # 主暴露 / 密度
    df["Total_ClBr_percapita"] = df["clbr_percap_g"]           # g/cap (来源官方人均)
    df["log2_percap"] = np.log2(df["Total_ClBr_percapita"] + EPS)
    df["Total_ClBr_density"] = df["clbr_total_kg"] / df["land_area_km2"].replace(0, np.nan)  # kg/km^2
    df["log2_total"] = np.log2(df["clbr_total_kg"] + EPS)
    df["log2_density"] = np.log2(df["Total_ClBr_density"] + EPS)

    # region / income 分层
    df["region"] = df["iso3"].map(region_of)
    df["is_high_income"] = df["income_grp"].str.startswith(("1.", "2."))
    df.loc[df["income_grp"].isna(), "is_high_income"] = np.nan

    # 结局 log
    for s in ("female", "male"):
        df["log_asir_" + s] = np.where(df["asir_" + s] > 0, np.log(df["asir_" + s]), np.nan)

    return df


# =========================================================================== #
# 通用 OLS
# =========================================================================== #
def fit_ols(df, ycol, exp_col, covs, add_region_fe=False):
    import statsmodels.api as sm

    cols = [ycol, exp_col] + covs
    sub = df[["iso3"] + cols].copy()
    if add_region_fe:
        sub["region"] = df.loc[sub.index, "region"]
    sub = sub.dropna()
    if len(sub) < 15 or sub[exp_col].nunique() < 2:
        return None, sub

    X_cols = [exp_col] + covs
    X = sub[X_cols].copy()
    if add_region_fe:
        X = pd.concat([X, pd.get_dummies(sub["region"], prefix="reg", drop_first=True).astype(float)],
                      axis=1)
    X = sm.add_constant(X)
    mod = sm.OLS(sub[ycol], X).fit(cov_type="HC1")
    return mod, sub


def _beta_row(mod, exp_col, n_countries, n_obs, **extra):
    beta = mod.params[exp_col]
    se = mod.bse[exp_col]
    lo, hi = mod.conf_int().loc[exp_col]
    p = mod.pvalues[exp_col]
    row = {
        "beta": beta, "se": se, "ci_lower": lo, "ci_upper": hi, "p_value": p,
        "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
        "r2": mod.rsquared,
        "n_countries": int(n_countries), "n_obs": int(n_obs),
    }
    row.update(extra)
    return row


# =========================================================================== #
# 主模型 (crude / adjusted / extended) -> total_clbr_primary_models.csv
# =========================================================================== #
def run_primary(df):
    rows = []
    for sex in ("female", "male"):
        ycol = f"log_asir_{sex}"
        exp = "log2_percap"
        for model, covs in [("crude", []), ("adjusted", CORE_COVS), ("extended", ALL_COVS)]:
            mod, sub = fit_ols(df, ycol, exp, covs)
            if mod is None:
                continue
            rows.append(_beta_row(mod, exp, sub["iso3"].nunique(), len(sub),
                                  sex=sex, model=model, exposure="Total_ClBr_percapita (g/cap)"))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "total_clbr_primary_models.csv"),
               index=False, encoding="utf-8-sig")
    print("  [primary]", len(rows), "models")
    return out


# =========================================================================== #
# continent FE 主模型 (协议 §6.1) -> 并入敏感性表
# =========================================================================== #
def run_continent_fe(df):
    rows = []
    for sex in ("female", "male"):
        ycol = f"log_asir_{sex}"
        mod, sub = fit_ols(df, ycol, "log2_percap", CORE_COVS, add_region_fe=True)
        if mod is None:
            continue
        rows.append(_beta_row(mod, "log2_percap", sub["iso3"].nunique(), len(sub),
                              sex=sex, model="adjusted + continent FE"))
    return pd.DataFrame(rows)


# =========================================================================== #
# region-specific β + forest 数据 -> total_clbr_region_results.csv
# =========================================================================== #
def run_region(df):
    rows = []
    small_regions = []
    for region in ["Africa", "Asia", "Europe", "North America", "Latin America", "Oceania"]:
        sub = df[df["region"] == region]
        for sex in ("female", "male"):
            ycol = f"log_asir_{sex}"
            mod, s = fit_ols(sub, ycol, "log2_percap", CORE_COVS)
            if mod is None:
                rows.append({"region": region, "sex": sex, "n_countries": sub["iso3"].nunique(),
                             "n_obs": 0, "beta": np.nan, "se": np.nan, "ci_lower": np.nan,
                             "ci_upper": np.nan, "p_value": np.nan,
                             "pct_change_per_doubling": np.nan, "r2": np.nan})
                continue
            if s["iso3"].nunique() < 10:
                small_regions.append((region, sex, int(s["iso3"].nunique())))
            rows.append(_beta_row(mod, "log2_percap", s["iso3"].nunique(), len(s),
                                  region=region, sex=sex,
                                  model="adjusted within region"))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "total_clbr_region_results.csv"),
               index=False, encoding="utf-8-sig")
    for r, sx, n in small_regions:
        print(f"  [region small-sample] {r}/{sx} n_countries={n}")
    print("  [region]", len(rows), "rows")
    return out


# =========================================================================== #
# RCS 非线性 (adjusted, 男女分开) -> total_clbr_rcs_results.csv
# =========================================================================== #
def run_rcs(df):
    import statsmodels.api as sm
    from scipy import stats as st

    rows = []
    rcs_curves = {}
    for sex in ("female", "male"):
        ycol = f"log_asir_{sex}"
        exp = "log2_percap"
        sub = df[["iso3", ycol, exp] + CORE_COVS].dropna().copy()
        if len(sub) < 20:
            continue
        knots = np.quantile(sub[exp].values, KNOT_Q)
        basis = fe07.rcs_basis(sub[exp].values, knots)
        n_spline = len(KNOT_Q) - 2
        spline_cols = [f"rcs_s{i+1}" for i in range(n_spline)]
        for i, col in enumerate(spline_cols):
            sub[col] = basis[:, i]

        X_cols = [exp] + spline_cols + CORE_COVS
        X = sm.add_constant(sub[X_cols])
        mod = sm.OLS(sub[ycol], X).fit(cov_type="HC1")

        # P-overall: 暴露线性项 + 全部样条系数联合为 0
        def _wald(idx):
            b = mod.params.values[idx]
            V = mod.cov_params().values[np.ix_(idx, idx)]
            stat = float(b @ np.linalg.inv(V) @ b)
            return stat, float(st.chi2.sf(stat, len(idx)))

        exp_idx = [X.columns.get_loc(c) for c in ([exp] + spline_cols)]
        spl_idx = [X.columns.get_loc(c) for c in spline_cols]
        try:
            _, p_overall = _wald(exp_idx)
        except Exception:  # noqa: BLE001
            p_overall = np.nan
        try:
            _, p_nonlin = _wald(spl_idx)
        except Exception:  # noqa: BLE001
            p_nonlin = np.nan

        rows.append({
            "sex": sex, "exposure": "Total_ClBr_percapita (g/cap)",
            "model": "adjusted RCS", "n_countries": int(sub["iso3"].nunique()),
            "n_obs": len(sub), "knots_quantiles": str(KNOT_Q),
            "linear_beta": mod.params[exp], "linear_p": mod.pvalues[exp],
            "p_overall": p_overall, "p_nonlinear": p_nonlin, "df_spline": n_spline,
            "conclusion_nonlinear": "nonlinear" if (p_nonlin is not None and p_nonlin < 0.05) else "linear",
        })
        print(f"  [rcs {sex}] n={len(sub)} P-overall={p_overall:.4g} P-nonlin={p_nonlin:.4g}")

        # 预测曲线 (95% CI)
        xr = np.linspace(sub[exp].min(), sub[exp].max(), 200)
        xmean = sub[CORE_COVS].mean()
        xr_df = pd.DataFrame({c: xmean[c] for c in CORE_COVS}, index=range(len(xr)))
        xr_df[exp] = xr
        xr_basis = fe07.rcs_basis(xr, knots)
        for i, col in enumerate(spline_cols):
            xr_df[col] = xr_basis[:, i]
        xr_df["const"] = 1.0
        pred = mod.get_prediction(xr_df[["const", exp] + spline_cols + CORE_COVS])
        summary = pred.summary_frame(alpha=0.05)
        rcs_curves[sex] = pd.DataFrame({
            "x": xr, "y": summary["mean"].values,
            "lo": summary["mean_ci_lower"].values, "hi": summary["mean_ci_upper"].values,
        })

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "total_clbr_rcs_results.csv"),
                              index=False, encoding="utf-8-sig")
    print("  [rcs] saved")

    # 附曲线网格数据 + rug 样本分布 (Spec): output/total_clbr_rcs_curves.csv
    curve_parts, rug_parts = [], []
    for sex, c in rcs_curves.items():
        cc = c.copy()
        cc["sex"] = sex
        cc["point_type"] = "curve"
        cc = cc.rename(columns={"x": "exposure_grid", "y": "estimate",
                                "lo": "lower95", "hi": "upper95"})
        curve_parts.append(cc[["sex", "point_type", "exposure_grid",
                               "estimate", "lower95", "upper95"]])
        rug_x = df[df[f"log_asir_{sex}"].notna() & df["log2_percap"].notna()]["log2_percap"].values
        rug_parts.append(pd.DataFrame({"sex": sex, "point_type": "rug",
                                       "exposure_grid": rug_x,
                                       "estimate": np.nan, "lower95": np.nan, "upper95": np.nan}))
    if curve_parts:
        curves_df = pd.concat(curve_parts + rug_parts, ignore_index=True)
        curves_df.to_csv(os.path.join(OUT, "total_clbr_rcs_curves.csv"),
                         index=False, encoding="utf-8-sig")
        print(f"  [rcs curves] saved {len(curves_df)} rows -> total_clbr_rcs_curves.csv")
    return rcs_curves


# =========================================================================== #
# UHC / income 分层 + interaction -> total_clbr_uhc_income_results.csv
# =========================================================================== #
def run_uhc_income(df):
    import statsmodels.api as sm

    rows = []

    def _split_est(sub, ycol, exp, group):     # group = low/high 标签
        mod, s = fit_ols(sub, ycol, exp, CORE_COVS)
        if mod is None:
            return None
        return _beta_row(mod, exp, s["iso3"].nunique(), len(s), stratum=group)

    # UHC 中位数分层 (Low UHC vs High UHC)
    uhc_valid = df.dropna(subset=["uhc_index"])
    uhc_med = uhc_valid["uhc_index"].median()
    df["uhc_stratum"] = "High UHC"
    df.loc[df["uhc_index"] <= uhc_med, "uhc_stratum"] = "Low UHC"
    df.loc[df["uhc_index"].isna(), "uhc_stratum"] = np.nan

    # income 分层 (High income vs Low/Middle income)
    df["income_stratum"] = "Low/Middle income"
    df.loc[df["is_high_income"] == True, "income_stratum"] = "High income"  # noqa: E712
    df.loc[df["is_high_income"].isna(), "income_stratum"] = np.nan

    def _interaction_p(sub, ycol, exp, group_col, covs=CORE_COVS):
        d = sub.dropna(subset=[ycol, exp, group_col] + covs).copy()
        if len(d) < 20 or d[group_col].nunique() < 2:
            return np.nan, 0, 0
        d["group_bin"] = (d[group_col] == d[group_col].iloc[0]).astype(int) if d[group_col].nunique() == 2 else np.nan
        d = d.dropna(subset=["group_bin"]) if d["group_bin"].notna().any() else d
        if d["group_bin"].nunique() < 2:
            return np.nan, 0, 0
        X = sm.add_constant(d[[exp] + covs + ["group_bin"]])
        X["exp_x_group"] = X[exp] * X["group_bin"]
        mod = sm.OLS(d[ycol], X).fit(cov_type="HC1")
        p = mod.pvalues["exp_x_group"]
        return p, int(d["iso3"].nunique()), int(len(d))

    for strat_key, strata in [("uhc", ["Low UHC", "High UHC"]), ("income", ["Low/Middle income", "High income"])]:
        gcol = "uhc_stratum" if strat_key == "uhc" else "income_stratum"
        for sex in ("female", "male"):
            ycol = f"log_asir_{sex}"
            sub_sex = df[df[ycol].notna() & df[gcol].notna()]
            for grp in strata:
                sub = sub_sex[sub_sex[gcol] == grp]
                r = _split_est(sub, ycol, "log2_percap", grp)
                if r is not None:
                    r.update({"stratification": strat_key, "sex": sex,
                              "group_median": uhc_med if strat_key == "uhc" else np.nan})
                    rows.append(r)
            inter_p, n_cc, n_obs = _interaction_p(sub_sex, ycol, "log2_percap", gcol)
            # 用与主模型一致的 exposure 标签记录 interaction
            rows.append({
                "stratification": f"{strat_key}_interaction", "sex": sex,
                "stratum": f"{gcol} interaction", "beta": np.nan, "se": np.nan,
                "ci_lower": np.nan, "ci_upper": np.nan, "p_value": inter_p,
                "pct_change_per_doubling": np.nan, "r2": np.nan,
                "n_countries": n_cc, "n_obs": n_obs,
                "group_median": uhc_med if strat_key == "uhc" else np.nan,
                "interaction_p_value": inter_p,
            })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "total_clbr_uhc_income_results.csv"),
               index=False, encoding="utf-8-sig")
    print("  [uhc/income]", len(rows), "rows")
    return out, uhc_med


# =========================================================================== #
# 敏感性分析 -> total_clbr_sensitivity_results.csv
# =========================================================================== #
def run_sensitivity(df):
    rows = []

    def _add(desc, sex, sub, exp, covs=CORE_COVS, add_fe=False):
        mod, s = fit_ols(sub, f"log_asir_{sex}", exp, covs, add_region_fe=add_fe)
        if mod is None:
            rows.append({"analysis": desc, "sex": sex, "n_countries": sub["iso3"].nunique(),
                         "n_obs": 0, "beta": np.nan, "se": np.nan, "ci_lower": np.nan,
                         "ci_upper": np.nan, "p_value": np.nan,
                         "pct_change_per_doubling": np.nan, "r2": np.nan})
            return
        rows.append(_beta_row(mod, exp, s["iso3"].nunique(), len(s),
                              analysis=desc, sex=sex))

    for sex in ("female", "male"):
        # 人均 -> 国家总排放
        _add("SEN: per-capita -> total national emission", sex, df, "log2_total")
        # 人均 -> 单位面积排放密度
        den = df[df["Total_ClBr_density"].notna()]
        _add("SEN: per-capita -> emission density (kg/km2)", sex, den, "log2_density")
        # 2018 ASIR -> 2018-2021 mean ASIR
        mean_df = df.copy()
        for s in ("female", "male"):
            mean_df[f"log_asir_mean_{s}"] = np.where(
                mean_df[f"asir_{s}"] > 0, np.log(mean_df[f"asir_{s}"]), np.nan)
        # (注意: 这里用 2018 单年; 2018-2021 mean 需单独重算, 见下方)
        _add("SEN: 2018 ASIR (single-year)", sex, df, "log2_percap")
        # 加入 / 不加入 continent FE (adjusted 已含协变量; 加 FE)
        _add("SEN: + continent fixed effects", sex, df, "log2_percap", add_fe=True)
        # 排除人口极小国家
        big = df[(df["pop_effective"].isna()) | (df["pop_effective"] >= SMALL_COUNTRY_POP)]
        _add(f"SEN: exclude population < {SMALL_COUNTRY_POP:,}", sex, big, "log2_percap")
        # 排除极端排放国家 (per-capita 上下 1%)
        sub_ex = df.dropna(subset=["log2_percap"])
        lo, hi = sub_ex["log2_percap"].quantile(0.01), sub_ex["log2_percap"].quantile(0.99)
        core = sub_ex[(sub_ex["log2_percap"] >= lo) & (sub_ex["log2_percap"] <= hi)]
        _add("SEN: exclude extreme per-capita (P1-P99)", sex, core, "log2_percap")

    # 2018-2021 mean ASIR 敏感性 (需单独读 asir_country.csv 的多年平均)
    asir = pd.read_csv(os.path.join(OUT, "asir_country.csv"), encoding="utf-8-sig")
    m = asir[asir["year"].between(YEAR, YEAR + 3)][["iso3", "sex", "asir"]]
    mmean = m.groupby(["iso3", "sex"])["asir"].mean().reset_index()
    mpiv = mmean.pivot_table(index="iso3", columns="sex", values="asir", aggfunc="first").reset_index()
    mpiv.columns = ["iso3", "mean_female", "mean_male"]
    df2 = df.merge(mpiv, on="iso3", how="left")
    for sex in ("female", "male"):
        s_mean = df2.copy()
        s_mean[f"log_asir_mean_{sex}"] = np.where(s_mean[f"mean_{sex}"] > 0,
                                                  np.log(s_mean[f"mean_{sex}"]), np.nan)
        ycol = f"log_asir_mean_{sex}"
        # 就地跑 reg (val 用同列名)
        mod_df = s_mean[["iso3", ycol, "log2_percap"] + CORE_COVS].dropna()
        if len(mod_df) >= 15:
            import statsmodels.api as sm
            X = sm.add_constant(mod_df[["log2_percap"] + CORE_COVS])
            mod = sm.OLS(mod_df[ycol], X).fit(cov_type="HC1")
            rows.append(_beta_row(mod, "log2_percap", mod_df["iso3"].nunique(), len(mod_df),
                                  analysis="SEN: 2018-2021 mean ASIR", sex=sex))
        else:
            rows.append({"analysis": "SEN: 2018-2021 mean ASIR", "sex": sex,
                         "n_countries": mod_df["iso3"].nunique(), "n_obs": len(mod_df),
                         "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                         "p_value": np.nan, "pct_change_per_doubling": np.nan, "r2": np.nan})

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "total_clbr_sensitivity_results.csv"),
               index=False, encoding="utf-8-sig")
    print("  [sensitivity]", len(rows), "rows")
    return out


# =========================================================================== #
# Figure 1: 全球 Total Cl/Br-PAHs 排放地图 (log2 per-capita)
# =========================================================================== #
def draw_country_map(ax, value_by_iso3, norm, cmap, title, cbar_label, cax=None):
    from cartopy.io import shapereader
    import cartopy.crs as ccrs

    reader = shapereader.Reader(SHP_PATH)
    for rec in reader.records():
        iso = _iso3_of(rec)
        if iso in value_by_iso3 and value_by_iso3[iso] is not None and np.isfinite(value_by_iso3[iso]):
            color = cmap(norm(value_by_iso3[iso]))
        else:
            color = "#d9d9d9"
        geom = rec.geometry
        if geom is None:
            continue
        try:
            ax.add_geometries([geom], crs=ccrs.PlateCarree(), facecolor=color,
                              edgecolor="0.4", linewidth=0.2)
        except Exception:  # noqa: BLE001
            continue
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    from matplotlib.cm import ScalarMappable
    sm_ = ScalarMappable(norm=norm, cmap=cmap)
    sm_.set_array([])
    cb = plt.colorbar(sm_, ax=ax, orientation="horizontal", pad=0.02, fraction=0.045, aspect=30)
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)


def plot_map(df):
    import cartopy.crs as ccrs
    val = {}
    for _, r in df.iterrows():
        if pd.notna(r["log2_percap"]):
            val[r["iso3"]] = r["log2_percap"]
    vals = np.array(list(val.values()), dtype=float)
    vmin, vmax = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    proj = ccrs.Robinson(central_longitude=0)
    fig, ax = plt.subplots(figsize=(14, 7), subplot_kw={"projection": proj})
    draw_country_map(ax, val, norm, plt.get_cmap("viridis"),
                     "Global Total Cl/Br-PAHs per-capita emissions, 2018",
                     r"log$_2$(Total Cl/Br-PAHs per capita, g/cap)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Figure1_Total_ClBrPAHs_map.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "Figure1_Total_ClBrPAHs_map.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  [fig1] saved map")


# =========================================================================== #
# Supplementary 4-panel 图
# =========================================================================== #
def _forest(ax, rows, xlabel, title, ylabel_key, label_key,
            sig_color="#d62728", n_color="#1f77b4"):
    """rows: list of dict with beta, ci_lower, ci_upper, p_value, label. 从上到下。"""
    rows = [r for r in rows if pd.notna(r.get("beta"))]
    if not rows:
        ax.text(0.5, 0.5, "no estimable rows", ha="center", va="center")
        ax.axis("off")
        return
    rows = rows[::-1]  # 顶部为第一行
    y = np.arange(len(rows))
    ax.axvline(0, color="grey", lw=1.2, ls="--", zorder=0)
    for yi, r in zip(y, rows):
        color = sig_color if (pd.notna(r.get("p_value")) and r["p_value"] < 0.05) else n_color
        ax.plot([r["ci_lower"], r["ci_upper"]], [yi, yi], color=color, lw=2, zorder=1)
        ax.plot(r["beta"], yi, "o", color=color, ms=6, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([str(r[label_key]) for r in rows], fontsize=7)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)


def plot_supplementary(df, rcs_curves, primary, region, uhc_income):
    fig = plt.figure(figsize=(16, 11), dpi=200)

    # --- Panel A/B: female / male adjusted RCS + rug ---
    for i, (sex, label) in enumerate([("female", "Female"), ("male", "Male")]):
        ax = fig.add_subplot(2, 2, i + 1)
        if sex in rcs_curves:
            c = rcs_curves[sex]
            ax.fill_between(c["x"], c["lo"], c["hi"], color="#1b9e77", alpha=0.18, label="95% CI")
            ax.plot(c["x"], c["y"], color="#1b9e77", lw=2.4, label="Adjusted RCS")
            # rug
            exp_vals = df[df[f"log_asir_{sex}"].notna() & df["log2_percap"].notna()]["log2_percap"].values
            ax.plot(exp_vals, np.full_like(exp_vals, ax.get_ylim()[0]), "|", color="0.4", ms=7, alpha=0.5)
            ax.set_title(f"{label} adjusted RCS (n={len(c)})", fontsize=10, fontweight="bold")
        else:
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
            ax.set_title(f"{label}", fontsize=10, fontweight="bold")
        ax.set_xlabel(r"log$_2$(Total Cl/Br-PAHs per capita)", fontsize=8)
        ax.set_ylabel("log(ASIR)", fontsize=8)
        ax.legend(frameon=False, fontsize=7)

    # --- Panel C: crude / adjusted / extended forest ---
    ax_c = fig.add_subplot(2, 2, 3)
    c_rows = []
    for _, r in primary.iterrows():
        c_rows.append({
            "beta": r["beta"], "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
            "p_value": r["p_value"],
            "label": f"{r['sex']} [{r['model']}]",
        })
    _forest(ax_c, c_rows, "β per doubling (log ASIR)",
            "C  Crude / Adjusted / Extended", None, "label")

    # --- Panel D: region- / UHC-stratified forest ---
    ax_d = fig.add_subplot(2, 2, 4)
    d_rows = []
    for _, r in region.iterrows():
        if pd.notna(r.get("beta")):
            d_rows.append({
                "beta": r["beta"], "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
                "p_value": r["p_value"],
                "label": f"{r['region']} [{r['sex']}]",
            })
    uhc_rows = uhc_income[uhc_income["stratification"].isin(["uhc", "income"])]
    for _, r in uhc_rows.iterrows():
        if pd.notna(r.get("beta")):
            d_rows.append({
                "beta": r["beta"], "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
                "p_value": r["p_value"],
                "label": f"{r['stratum']} [{r['sex']}]",
            })
    _forest(ax_d, d_rows, "β per doubling (log ASIR)",
            "D  Region / UHC / income stratification", None, "label")

    fig.suptitle("Supplementary Figure — Total Cl/Br-PAHs cross-sectional analysis (2018)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG, "Supplementary_Figure_Total_ClBrPAHs_crosssection.pdf"),
                dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "Supplementary_Figure_Total_ClBrPAHs_crosssection.png"),
                dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  [supp fig] saved")


# =========================================================================== #
# 补充汇总表 (Spec): output/tables/table_total_clbr_supplementary.csv
#   Sex | Model | N | β | 95% CI | P | % change per doubling + region/UHC/income/sensitivity
# =========================================================================== #
def write_supplementary_table(primary, region, uhc_income, sens):
    rows = []

    def _row(section, sex, model, n, n_c, detail, beta, lo, hi, p, pct):
        return {"section": section, "sex": sex, "model": model, "n": n,
                "n_countries": n_c, "beta": beta, "ci_lower": lo, "ci_upper": hi,
                "p_value": p, "pct_change_per_doubling": pct, "detail": detail}

    # 主模型 (crude / adjusted / extended)
    for _, r in primary.iterrows():
        rows.append(_row("Primary", r["sex"], r["model"], r["n_obs"], r["n_countries"],
                         "", r["beta"], r["ci_lower"], r["ci_upper"],
                         r["p_value"], r["pct_change_per_doubling"]))

    # region 分层
    for _, r in region.iterrows():
        rows.append(_row("Region", r["sex"], "adjusted within region", r["n_obs"],
                         r["n_countries"], r["region"], r["beta"], r["ci_lower"],
                         r["ci_upper"], r["p_value"], r["pct_change_per_doubling"]))

    # UHC / income 分层 (不含无暴露系数的 interaction 行)
    for _, r in uhc_income.iterrows():
        if str(r["stratification"]).endswith("_interaction"):
            continue
        rows.append(_row("UHC/Income", r["sex"], "adjusted stratified", r["n_obs"],
                         r["n_countries"], f"{r['stratification']} / {r['stratum']}",
                         r["beta"], r["ci_lower"], r["ci_upper"],
                         r["p_value"], r["pct_change_per_doubling"]))

    # 敏感性分析
    for _, r in sens.iterrows():
        rows.append(_row("Sensitivity", r["sex"], "adjusted sensitivity", r["n_obs"],
                         r["n_countries"], r["analysis"], r["beta"], r["ci_lower"],
                         r["ci_upper"], r["p_value"], r["pct_change_per_doubling"]))

    # 交互检验 (仅 P 值, 无单一 β)
    for _, r in uhc_income.iterrows():
        if not str(r["stratification"]).endswith("_interaction"):
            continue
        rows.append(_row("Interaction", r["sex"], f"{r['stratification']}_interaction",
                         r["n_obs"], r["n_countries"], str(r.get("stratum", "")),
                         np.nan, np.nan, np.nan, r["p_value"], np.nan))

    out = pd.DataFrame(rows)[["section", "sex", "model", "n", "n_countries", "beta",
                              "ci_lower", "ci_upper", "p_value",
                              "pct_change_per_doubling", "detail"]]
    os.makedirs(cfg.TABLE_DIR, exist_ok=True)
    out_path = os.path.join(cfg.TABLE_DIR, "table_total_clbr_supplementary.csv")
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  [supp table] saved {len(out)} rows -> table_total_clbr_supplementary.csv")
    return out


# =========================================================================== #
# 主流程
# =========================================================================== #
def main():
    cfg.ensure_dirs()
    os.makedirs(FIG, exist_ok=True)
    print("=" * 70)
    print("Total Cl/Br-PAHs 2018 国家级横截面模块")
    print("=" * 70)

    df = build_master()
    print(f"\nMaster table: {df['iso3'].nunique()} countries")
    print(f"  有 per-capita: {df['Total_ClBr_percapita'].notna().sum()} (总排放 kg: {df['clbr_total_kg'].notna().sum()})")
    print(f"  有 ASIR: {df['asir_female'].notna().sum()} / {df['asir_male'].notna().sum()} "
          f"| 有 land area: {df['land_area_km2'].notna().sum()}")
    print(f"  有 GDP: {df['log_gdp'].notna().sum()} | UHC: {df['uhc_index'].notna().sum()}")

    # 保存 master
    df.to_csv(os.path.join(OUT, "total_clbr_master_2018.csv"), index=False, encoding="utf-8-sig")
    print(f"  [master] saved {len(df)} rows -> total_clbr_master_2018.csv")

    # 主模型 (crude / adjusted / extended)
    primary = run_primary(df)

    # continent FE 主模型 (协议 §6.1)
    cont_fe = run_continent_fe(df)
    if len(cont_fe):
        cont_fe.to_csv(os.path.join(OUT, "total_clbr_continent_fe.csv"),
                       index=False, encoding="utf-8-sig")
        print(f"  [continent FE] saved {len(cont_fe)} rows -> total_clbr_continent_fe.csv")

    # region-specific β
    region = run_region(df)

    # RCS 非线性
    rcs_curves = run_rcs(df)

    # UHC / income 分层
    uhc_income, uhc_med = run_uhc_income(df)

    # 敏感性分析 (含 "SEN: + continent fixed effects" 项)
    sens = run_sensitivity(df)

    # 补充汇总表 (Spec): table_total_clbr_supplementary.csv
    write_supplementary_table(primary, region, uhc_income, sens)

    # Figure 1 地图
    plot_map(df)

    # Supplementary 4-panel 图
    try:
        plot_supplementary(df, rcs_curves, primary, region, uhc_income)
    except Exception as e:  # noqa: BLE001
        print(f"  [supp fig] WARNING: {e}")

    print("\n交付文件:")
    for f in ["clbr_land_area.csv", "total_clbr_master_2018.csv",
              "total_clbr_primary_models.csv", "total_clbr_rcs_results.csv",
              "total_clbr_rcs_curves.csv", "total_clbr_region_results.csv",
              "total_clbr_uhc_income_results.csv", "total_clbr_sensitivity_results.csv"]:
        p = os.path.join(OUT, f)
        print(f"  {'OK ' if os.path.exists(p) else 'MISS'} {p}")
    for f in ["table_total_clbr_supplementary.csv"]:
        p = os.path.join(cfg.TABLE_DIR, f)
        print(f"  {'OK ' if os.path.exists(p) else 'MISS'} {p}")
    for f in ["Figure1_Total_ClBrPAHs_map.pdf", "Figure1_Total_ClBrPAHs_map.png",
              "Supplementary_Figure_Total_ClBrPAHs_crosssection.pdf",
              "Supplementary_Figure_Total_ClBrPAHs_crosssection.png"]:
        p = os.path.join(FIG, f)
        print(f"  {'OK ' if os.path.exists(p) else 'MISS'} {p}")


if __name__ == "__main__":
    main()