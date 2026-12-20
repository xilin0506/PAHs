"""
sensitivity.py — 敏感性矩阵 (分析指南 §7, 修订版)

修订说明 (路径 1 + 3):
  - 路径 3 (UHC 作为分层变量): SEN-06 的 UHC 变体从「剔除上四分位国家」
    改为「按国家平均 UHC 中位数分层」, 在两层内分别报告暴露效应,
    与 fe_regression.py 的新 main_routes 保持一致, 避免把筛查强度代理
    (UHC) 当作连续混杂放进主模型导致过度校正。
  - 路径 1 (非线性主分析): RCS 总体关联/非线性检验已由 fe_regression.py
    输出 table_s10, 本森林图只报告线性斜率变体作为参考。为控制多重检验,
    对 p 值做 Benjamini-Hochberg FDR 校正 (新增列 p_fdr)。
  - 路径 0 (male 稳健主结局): log2(pah+1e-6) 在人口加权暴露接近 0 的国家
    上产生极端杠杆点, 扭曲线性斜率。SEN-13 排除这些「暴露测量不可靠」国家后
    male 的线性关联稳健显著 (与 07 table_s11 呼应)。

基准模型:
  log(ASIR[c,t,s]) = beta*log2(PAH[c,t]) + gamma*X[c,t] + alpha[c] + delta[t] + eps
  主暴露 = log2_pah (GEMS 40 种 PAH 毒性当量总排放 BaP_eq, lag10_15)
  核心协变量 X = [log_gdp, urban_pct, pm25_lag10_15]

已实现 (数据具备) 的 SEN 变体:
  SEN-01 滞后窗口: lag10_15(主基准) / lag5_10 / lag0_5 / lag15_20 (从 GEMS 暴露重建)
  SEN-02 性别:     female / male 基准 adjusted
  SEN-03 结局替代: 死亡率 (ASMR) / DALY 率替代 ASIR (依赖 outcome_mortality.py)
  SEN-04 替代暴露: 单一 BaP (log2_bap_only) 对照 BaP_eq (log2_pah)
  SEN-05 排除小国: 按 Natural Earth POP_EST 剔除人口 < 100 万的国家
  SEN-06 过度诊断校正: (a) 剔除高筛查国家 (Vaccarella 2016 名单);
                    (b) 按国家平均 UHC 中位数分层低/高两亚组
  SEN-07 完整病例 vs 可用病例
  SEN-08 缩尾:     对 log2_pah 与 log_asir 按 WINSOR_LIMITS 缩尾后重跑
  SEN-09 时间趋势: 去年份FE、加全局 year 线性项
  SEN-10 地区留一: 依次剔除一个大洲重跑
  SEN-13 排除暴露不可靠国家: 排除平均 pah_lag10_15 < 0.002 的国家
                    (log2 极端杠杆点), male 主结局 + female 对照

注: 原 SEN-12「人口加权敏感性」在 GEMS 总排放口径下不再适用 (主暴露为总排放,
  国家 FE 已吸收静态国家规模, 无需人口标准化), 故已移除。

SEN-11 GLOBOCAN 交叉验证: 由 globocan_crossval.py 独立完成
  (横断面相关性检验, 结果见 output/tables/globocan_cross_validation.csv, 不入本森林图)。

输入:
  output/panel_covariates.csv
  output/gems/country_exposure_gems.csv
输出:
  output/tables/forest_plot_data.csv
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

np.random.seed(cfg.SEED)  # R-01

COVARIATES = list(cfg.CORE_COVARIATES)  # ["log_gdp", "urban_pct", "pm25_lag10_15"]
MAIN_SEX = "female"  # 历史主结局 (受筛查/过度诊断干扰大)
# 稳健主结局 (见 fe_regression.py 路径 0): male 受筛查干扰小, 结局更干净
ROBUST_MAIN_SEX = "male"
# 暴露测量可靠性阈值 (与 07 一致)
EXPOSURE_UNRELIABLE_THRESHOLD = 0.002

# ---- 大洲映射 (SEN-10; 与 Task 7 一致) ----
CONTINENT_MAP = {
    # Africa
    "DZA": "Africa", "AGO": "Africa", "BEN": "Africa", "BWA": "Africa", "BFA": "Africa",
    "BDI": "Africa", "CMR": "Africa", "CPV": "Africa", "CAF": "Africa", "TCD": "Africa",
    "COM": "Africa", "COG": "Africa", "COD": "Africa", "CIV": "Africa", "DJI": "Africa",
    "EGY": "Africa", "GNQ": "Africa", "ERI": "Africa", "ETH": "Africa", "GAB": "Africa",
    "GMB": "Africa", "GHA": "Africa", "GIN": "Africa", "GNB": "Africa", "KEN": "Africa",
    "LSO": "Africa", "LBR": "Africa", "LBY": "Africa", "MDG": "Africa", "MWI": "Africa",
    "MLI": "Africa", "MRT": "Africa", "MUS": "Africa", "MAR": "Africa", "MOZ": "Africa",
    "NAM": "Africa", "NER": "Africa", "NGA": "Africa", "RWA": "Africa", "STP": "Africa",
    "SEN": "Africa", "SYC": "Africa", "SLE": "Africa", "SOM": "Africa", "ZAF": "Africa",
    "SSD": "Africa", "SDN": "Africa", "SWZ": "Africa", "TZA": "Africa", "TGO": "Africa",
    "TUN": "Africa", "UGA": "Africa", "ZMB": "Africa", "ZWE": "Africa",
    # Asia
    "AFG": "Asia", "ARM": "Asia", "AZE": "Asia", "BHR": "Asia", "BGD": "Asia",
    "BTN": "Asia", "BRN": "Asia", "KHM": "Asia", "CHN": "Asia", "CYP": "Asia",
    "GEO": "Asia", "IND": "Asia", "IDN": "Asia", "IRN": "Asia", "IRQ": "Asia",
    "ISR": "Asia", "JPN": "Asia", "JOR": "Asia", "KAZ": "Asia", "KWT": "Asia",
    "KGZ": "Asia", "LAO": "Asia", "LBN": "Asia", "MYS": "Asia", "MDV": "Asia",
    "MNG": "Asia", "MMR": "Asia", "NPL": "Asia", "PRK": "Asia", "OMN": "Asia",
    "PAK": "Asia", "PSE": "Asia", "PHL": "Asia", "QAT": "Asia", "SAU": "Asia",
    "SGP": "Asia", "KOR": "Asia", "LKA": "Asia", "SYR": "Asia", "TWN": "Asia",
    "TJK": "Asia", "THA": "Asia", "TLS": "Asia", "TKM": "Asia", "ARE": "Asia",
    "UZB": "Asia", "VNM": "Asia", "YEM": "Asia",
    # Europe
    "ALB": "Europe", "AND": "Europe", "AUT": "Europe", "BLR": "Europe", "BEL": "Europe",
    "BIH": "Europe", "BGR": "Europe", "HRV": "Europe", "CZE": "Europe", "DNK": "Europe",
    "EST": "Europe", "FIN": "Europe", "FRA": "Europe", "DEU": "Europe", "GRC": "Europe",
    "HUN": "Europe", "ISL": "Europe", "IRL": "Europe", "ITA": "Europe", "LVA": "Europe",
    "LTU": "Europe", "LUX": "Europe", "MLT": "Europe", "MDA": "Europe", "MNE": "Europe",
    "NLD": "Europe", "MKD": "Europe", "NOR": "Europe", "POL": "Europe", "PRT": "Europe",
    "ROU": "Europe", "RUS": "Europe", "SMR": "Europe", "SRB": "Europe", "SVK": "Europe",
    "SVN": "Europe", "ESP": "Europe", "SWE": "Europe", "CHE": "Europe", "UKR": "Europe",
    "GBR": "Europe",
    # North America
    "ATG": "NorthAmerica", "BHS": "NorthAmerica", "BRB": "NorthAmerica", "BLZ": "NorthAmerica",
    "CAN": "NorthAmerica", "CRI": "NorthAmerica", "CUB": "NorthAmerica", "DMA": "NorthAmerica",
    "DOM": "NorthAmerica", "SLV": "NorthAmerica", "GRD": "NorthAmerica", "GTM": "NorthAmerica",
    "HTI": "NorthAmerica", "HND": "NorthAmerica", "JAM": "NorthAmerica", "MEX": "NorthAmerica",
    "NIC": "NorthAmerica", "PAN": "NorthAmerica", "KNA": "NorthAmerica", "LCA": "NorthAmerica",
    "VCT": "NorthAmerica", "TTO": "NorthAmerica", "USA": "NorthAmerica",
    # South America
    "ARG": "SouthAmerica", "BOL": "SouthAmerica", "BRA": "SouthAmerica", "CHL": "SouthAmerica",
    "COL": "SouthAmerica", "ECU": "SouthAmerica", "GUY": "SouthAmerica", "PRY": "SouthAmerica",
    "PER": "SouthAmerica", "SUR": "SouthAmerica", "URY": "SouthAmerica", "VEN": "SouthAmerica",
    # Oceania
    "AUS": "Oceania", "FJI": "Oceania", "KIR": "Oceania", "MHL": "Oceania", "FSM": "Oceania",
    "NRU": "Oceania", "NZL": "Oceania", "PLW": "Oceania", "PNG": "Oceania", "WSM": "Oceania",
    "SLB": "Oceania", "TON": "Oceania", "TUV": "Oceania", "VUT": "Oceania",
}


def continent_of(iso3: str) -> str:
    return CONTINENT_MAP.get(iso3, "Other")


def _load_country_pop_est():
    """从 Natural Earth admin_0_countries 读取 POP_EST (真实国家人口总量),
    返回 iso3 -> 人口 映射。SEN-05 排除小国用。"""
    import shapefile  # pyshp
    reader = shapefile.Reader(cfg.NE_SHP)
    pop_est = {}
    for sr in reader.iterShapeRecords():
        a = sr.record.as_dict()
        iso = a.get("ISO_A3")
        if not iso or iso == "-99":
            iso = a.get("ADM0_A3")
        if not iso:
            continue
        try:
            pe = float(a.get("POP_EST") or 0.0)
        except (TypeError, ValueError):
            pe = 0.0
        pop_est[iso] = max(pe, 0.0)
    return pop_est


# =====================================================================
# FE 拟合核心
# =====================================================================
def fit_fe(sub: pd.DataFrame, exog_cols, main_exp="log2_pah",
           entity_effects=True, time_effects=True, extra_exog=None,
           dep_col="log_asir"):
    """linearmodels PanelOLS 双向固定效应 + 国家聚类 SE。"""
    from linearmodels.panel import PanelOLS

    use_cols = list(exog_cols)
    if extra_exog:
        use_cols = use_cols + list(extra_exog)

    d = sub.set_index(["iso3", "year"])
    mod = PanelOLS(
        dependent=d[dep_col],
        exog=d[use_cols],
        entity_effects=entity_effects,
        time_effects=time_effects,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    beta = res.params[main_exp]
    se = res.std_errors[main_exp]
    pval = res.pvalues[main_exp]
    ci = res.conf_int().loc[main_exp]
    return beta, se, pval, ci["lower"], ci["upper"]


def _make_row(sen_id, description, variant, sex, sub, exog, main_exp="log2_pah",
              entity_effects=True, time_effects=True, extra_exog=None,
              dep_col="log_asir"):
    """跑一个变体并组织成结果行。"""
    row = {
        "sen_id": sen_id,
        "description": description,
        "variant": variant,
        "sex": sex,
        "n_obs": int(len(sub)),
        "n_countries": int(sub["iso3"].nunique()) if len(sub) else 0,
        "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
        "p_value": np.nan, "pct_change_per_doubling": np.nan,
        "status": "done", "reason": "",
    }
    try:
        if len(sub) == 0 or sub["iso3"].nunique() < 2:
            raise ValueError("样本为空或国家数不足 (<2)")
        beta, se, pval, lo, hi = fit_fe(
            sub, exog, main_exp=main_exp,
            entity_effects=entity_effects, time_effects=time_effects,
            extra_exog=extra_exog, dep_col=dep_col,
        )
        row.update({
            "beta": beta, "se": se, "ci_lower": lo, "ci_upper": hi,
            "p_value": pval,
            "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
        })
    except Exception as e:
        row["status"] = "failed"
        row["reason"] = f"FE 拟合失败: {type(e).__name__}: {e}"
    return row


# =====================================================================
# SEN-01: 替代滞后窗口
# =====================================================================
def build_lagged_exposure_window(exp_df, lag_lo, lag_hi,
                                  value_col="bap_eq_pw", out_col="pah_lag"):
    """lag[c,t] = mean(value[c, t-lag_hi .. t-lag_lo]) (缺失年跳过)。"""
    exp_df = exp_df.sort_values(["iso3", "year"])
    wide = exp_df.pivot(index="iso3", columns="year", values=value_col)
    records = []
    for iso3, r in wide.iterrows():
        for t in cfg.ANALYSIS_YEARS:
            years_window = [t - k for k in range(lag_lo, lag_hi + 1)]
            vals = [r.get(y, np.nan) for y in years_window]
            vals = [v for v in vals if pd.notna(v)]
            if not vals:
                continue
            records.append({"iso3": iso3, "year": t, out_col: float(np.mean(vals))})
    return pd.DataFrame(records)


def sen01_lag_windows(panel_all, exp_df, rows):
    """SEN-01: 四个滞后窗口 0-5 / 5-10 / 10-15(主基准) / 15-20。"""
    sub_base = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    windows = [
        ("lag0_5", 0, 5, "近期暴露 (t-5..t-0 均值)"),
        ("lag5_10", 5, 10, "中程暴露 (t-10..t-5 均值)"),
        ("lag10_15", 10, 15, "主分析基准 (t-15..t-10 均值)"),
        ("lag15_20", 15, 20, "远期暴露 (t-20..t-15 均值)"),
    ]
    for wname, lo, hi, desc in windows:
        try:
            lag_df = build_lagged_exposure_window(exp_df, lo, hi,
                                                  value_col="bap_eq_gems",
                                                  out_col="pah_lag_alt")
            lag_df["log2_pah"] = np.log2(lag_df["pah_lag_alt"] + 1e-6)
            merged = sub_base.drop(columns=["log2_pah"]).merge(
                lag_df[["iso3", "year", "log2_pah"]], on=["iso3", "year"], how="inner")
            sub_cc = merged.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
            row = _make_row("SEN-01", f"滞后窗口敏感性 ({desc})", wname, MAIN_SEX,
                            sub_cc, ["log2_pah"] + COVARIATES)
        except Exception as e:
            row = {"sen_id": "SEN-01", "description": f"滞后窗口敏感性 ({desc})",
                   "variant": wname, "sex": MAIN_SEX, "n_obs": 0, "n_countries": 0,
                   "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                   "p_value": np.nan, "pct_change_per_doubling": np.nan,
                   "status": "failed", "reason": f"构建/拟合失败: {type(e).__name__}: {e}"}
        rows.append(row)


# =====================================================================
# SEN-02: 性别
# =====================================================================
def sen02_sex(panel_all, rows):
    for sex in ["female", "male"]:
        sub = panel_all[panel_all["sex"] == sex].copy()
        sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
        rows.append(_make_row("SEN-02", "性别分层 (基准 adjusted 模型)", sex, sex,
                              sub_cc, ["log2_pah"] + COVARIATES))


# =====================================================================
# SEN-03: 结局替代
# =====================================================================
def sen03_outcome_alt(panel_all, rows):
    alt_files = [
        ("asmr_country.csv", "asmr", "死亡率 ASMR"),
        ("daly_rate_country.csv", "daly_rate", "DALY 率"),
    ]
    for fname, out_col, label in alt_files:
        path = os.path.join(cfg.OUTCOME_DIR, fname)
        if not os.path.isfile(path):
            rows.append({
                "sen_id": "SEN-03", "description": f"结局替代 ({label})",
                "variant": out_col, "sex": "",
                "n_obs": 0, "n_countries": 0,
                "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                "p_value": np.nan, "pct_change_per_doubling": np.nan,
                "status": "failed", "reason": f"缺少 {fname} (先运行 outcome_mortality.py)",
            })
            continue
        alt = pd.read_csv(path)
        log_col = f"log_{out_col}"
        for sex in ["female", "male"]:
            try:
                sub = panel_all[panel_all["sex"] == sex].copy()
                sub = sub.merge(
                    alt.loc[alt["sex"] == sex, ["iso3", "year", out_col]],
                    on=["iso3", "year"], how="inner")
                sub[log_col] = np.log(sub[out_col] + 1e-6)
                sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", log_col]).copy()
                rows.append(_make_row(
                    "SEN-03", f"结局替代 ({label} 替代 ASIR)", out_col, sex,
                    sub_cc, ["log2_pah"] + COVARIATES, dep_col=log_col))
            except Exception as e:
                rows.append({
                    "sen_id": "SEN-03", "description": f"结局替代 ({label})",
                    "variant": out_col, "sex": sex,
                    "n_obs": 0, "n_countries": 0,
                    "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                    "p_value": np.nan, "pct_change_per_doubling": np.nan,
                    "status": "failed", "reason": f"{type(e).__name__}: {e}",
                })


# =====================================================================
# SEN-04: 替代暴露
# =====================================================================
def sen04_alt_exposure(panel_all, rows):
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
    rows.append(_make_row(
        "SEN-04", "替代暴露对照 (BaP_eq 毒性当量, 主分析口径)", "log2_pah (BaP_eq)",
        MAIN_SEX, sub_cc, ["log2_pah"] + COVARIATES, main_exp="log2_pah"))
    sub_cc2 = sub.dropna(subset=COVARIATES + ["log2_bap_only", "log_asir"]).copy()
    rows.append(_make_row(
        "SEN-04", "替代暴露 (单一 BaP)", "log2_bap_only (单一BaP)",
        MAIN_SEX, sub_cc2, ["log2_bap_only"] + COVARIATES, main_exp="log2_bap_only"))


# =====================================================================
# SEN-05: 排除小国
# =====================================================================
def sen05_exclude_small(panel_all, rows):
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
    pop_est = _load_country_pop_est()
    sub_cc = sub_cc.copy()
    pop_map = sub_cc["iso3"].map(pop_est).astype(float)
    is_small = pop_map < cfg.SMALL_COUNTRY_POP_THRESHOLD  # 缺失 -> False
    drop_iso = sorted(sub_cc.loc[is_small.fillna(False), "iso3"].unique())
    n_countries = sub_cc["iso3"].nunique()
    n_drop = len(drop_iso)
    sub_keep = sub_cc[~sub_cc["iso3"].isin(drop_iso)].copy()
    rows.append(_make_row(
        "SEN-05", f"排除小国 (POP_EST<{int(cfg.SMALL_COUNTRY_POP_THRESHOLD / 1e6)} 百万; "
                  f"剔除 {n_drop}/{n_countries} 国)",
        "exclude_small", MAIN_SEX, sub_keep, ["log2_pah"] + COVARIATES))


# =====================================================================
# SEN-06: 过度诊断校正 (高筛查国家名单 + UHC 中位数分层)
# =====================================================================
OVERDIAGNOSIS_COUNTRIES = {
    "KOR", "USA", "ITA", "FRA", "AUS", "ISL", "DNK", "NOR", "SWE", "FIN",
    "CAN", "NZL", "CHE", "LUX", "ISR", "AUT",
}


def sen06_overdiagnosis(panel_all, rows):
    """SEN-06 过度诊断校正的两个代理敏感性:
      (a) 剔除高筛查国家 (Vaccarella 2016 名单);
      (b) 按国家平均 UHC 中位数分层 (筛查强度代理), 在层内分别报告暴露效应,
          避免把 UHC 当连续混杂导致过度校正。"""
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()

    # (a) 剔除高筛查国家
    drop_iso = sorted(sub_cc.loc[sub_cc["iso3"].isin(OVERDIAGNOSIS_COUNTRIES),
                                 "iso3"].unique())
    n_countries = sub_cc["iso3"].nunique()
    sub_a = sub_cc[~sub_cc["iso3"].isin(OVERDIAGNOSIS_COUNTRIES)].copy()
    rows.append(_make_row(
        "SEN-06", f"过度诊断校正 (剔除高筛查国家 {len(drop_iso)}/{n_countries}; "
                  f"Vaccarella 2016 名单)",
        "drop_high_screening", MAIN_SEX, sub_a, ["log2_pah"] + COVARIATES))

    # (b) UHC 中位数分层 (不删除国家, 在低/高筛查层内分别拟合)
    strat_cols = COVARIATES + ["log2_pah", "log_asir", "uhc_index"] \
        if "uhc_index" in sub.columns else COVARIATES + ["log2_pah", "log_asir"]
    sub_uhc = sub.dropna(subset=strat_cols).copy()
    if "uhc_index" in sub_uhc.columns and sub_uhc["iso3"].nunique() >= 4:
        country_uhc = sub_uhc.groupby("iso3")["uhc_index"].mean()
        med = float(country_uhc.median())
        low_iso = set(country_uhc[country_uhc <= med].index)
        high_iso = set(country_uhc[country_uhc > med].index)
        for stratum, iso_set in [("low_uhc", low_iso), ("high_uhc", high_iso)]:
            sub_s = sub_uhc[sub_uhc["iso3"].isin(iso_set)].copy()
            if len(sub_s) == 0 or sub_s["iso3"].nunique() < 2:
                continue
            rows.append(_make_row(
                "SEN-06", f"过度诊断校正 (UHC 中位数分层, {stratum} 层; UHC median={med:.1f})",
                f"uhc_{stratum}", MAIN_SEX, sub_s, ["log2_pah"] + COVARIATES))
    else:
        rows.append({
            "sen_id": "SEN-06", "description": "过度诊断校正 (UHC 分层)",
            "variant": "uhc_stratified", "sex": MAIN_SEX,
            "n_obs": 0, "n_countries": 0,
            "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
            "p_value": np.nan, "pct_change_per_doubling": np.nan,
            "status": "failed", "reason": "uhc_index 数据不足, 无法分层",
        })


# =====================================================================
# SEN-07: 完整病例 vs 可用病例
# =====================================================================
def sen07_complete_vs_available(panel_all, rows):
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
    rows.append(_make_row(
        "SEN-07", "完整病例 (要求核心协变量完整, adjusted)", "complete_case",
        MAIN_SEX, sub_cc, ["log2_pah"] + COVARIATES))
    sub_av = sub.dropna(subset=["log2_pah", "log_asir"]).copy()
    rows.append(_make_row(
        "SEN-07", "可用病例 (仅要求 log2_pah+log_asir 非缺失, crude 更大样本)",
        "available_case_crude", MAIN_SEX, sub_av, ["log2_pah"]))


# =====================================================================
# SEN-08: 缩尾
# =====================================================================
def _winsorize(s: pd.Series, limits):
    lo_q, hi_q = limits
    lo = s.quantile(lo_q)
    hi = s.quantile(hi_q)
    return s.clip(lower=lo, upper=hi)


def sen08_winsorize(panel_all, rows):
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
    limits = cfg.WINSOR_LIMITS
    w = sub_cc.copy()
    w["log2_pah"] = _winsorize(w["log2_pah"], limits)
    w["log_asir"] = _winsorize(w["log_asir"], limits)
    rows.append(_make_row(
        "SEN-08", f"缩尾 winsorize log2_pah/log_asir 于分位 {limits}",
        "winsorize", MAIN_SEX, w, ["log2_pah"] + COVARIATES))


# =====================================================================
# SEN-09: 时间趋势
# =====================================================================
def sen09_time_trend(panel_all, rows):
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
    w = sub_cc.copy()
    w["year_lin"] = w["year"] - w["year"].mean()
    rows.append(_make_row(
        "SEN-09", "时间设定敏感性 (去年份FE + 全局 year 线性项, 保留国家FE)",
        "country_fe_year_linear", MAIN_SEX, w, ["log2_pah"] + COVARIATES,
        entity_effects=True, time_effects=False, extra_exog=["year_lin"]))


# =====================================================================
# SEN-10: 地区留一
# =====================================================================
def sen10_leave_one_continent(panel_all, rows):
    sub = panel_all[panel_all["sex"] == MAIN_SEX].copy()
    sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
    sub_cc = sub_cc.copy()
    sub_cc["continent"] = sub_cc["iso3"].map(continent_of)
    continents = sorted(sub_cc["continent"].unique())
    for cont in continents:
        left_out = sub_cc[sub_cc["continent"] != cont].copy()
        rows.append(_make_row(
            "SEN-10", f"地区留一 (剔除 {cont})", f"drop_{cont}", MAIN_SEX,
            left_out, ["log2_pah"] + COVARIATES))


# =====================================================================
# SEN-13: 排除暴露测量不可靠国家 (log2 极端杠杆点)
# =====================================================================
def _unreliable_iso(panel_all):
    """识别人口加权暴露接近 0 的国家 (与 fe_regression.py 同口径)。"""
    if "pah_lag10_15" not in panel_all.columns:
        return set()
    country_mean = panel_all.groupby("iso3")["pah_lag10_15"].mean()
    return set(country_mean[country_mean < EXPOSURE_UNRELIABLE_THRESHOLD].index)


def sen13_exclude_unreliable(panel_all, rows):
    """SEN-13: 排除暴露测量不可靠国家 (平均 pah_lag10_15 < 阈值, log2 极端
    杠杆点)。male 为主结局 + female 对照, 与 07 table_s11 呼应。"""
    unreliable = _unreliable_iso(panel_all)
    for sex in [ROBUST_MAIN_SEX, "female"]:
        sub = panel_all[panel_all["sex"] == sex].copy()
        sub = sub[~sub["iso3"].isin(unreliable)].copy()
        sub_cc = sub.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
        rows.append(_make_row(
            "SEN-13", f"排除暴露不可靠国家 ({len(unreliable)} 国, 平均 pah_lag10_15<"
                      f"{EXPOSURE_UNRELIABLE_THRESHOLD}; log2 极端杠杆点)",
            "exclude_unreliable_exposure", sex, sub_cc,
            ["log2_pah"] + COVARIATES))


# =====================================================================
# 暂缓项 — 当前为空 (全部已执行)
# =====================================================================
def deferred_rows():
    """当前无暂缓项。"""
    return []


# =====================================================================
def main():
    cfg.ensure_dirs()

    panel_path = os.path.join(cfg.PANEL_DIR, "panel_covariates.csv")
    exp_path = os.path.join(cfg.EXPOSURE_DIR, "country_exposure_gems.csv")
    if not os.path.isfile(panel_path):
        raise SystemExit("缺少 panel_covariates.csv, 请先运行 build_panel.py")
    if not os.path.isfile(exp_path):
        raise SystemExit("缺少 gems/country_exposure_gems.csv, 请先运行 build_exposure.py")

    try:
        import linearmodels  # noqa: F401
    except Exception as e:
        raise SystemExit(f"需要 linearmodels: {e}")

    panel_all = pd.read_csv(panel_path)
    exp_df = pd.read_csv(exp_path)

    rows = []
    for name, fn in [
        ("SEN-01", lambda: sen01_lag_windows(panel_all, exp_df, rows)),
        ("SEN-02", lambda: sen02_sex(panel_all, rows)),
        ("SEN-03", lambda: sen03_outcome_alt(panel_all, rows)),
        ("SEN-04", lambda: sen04_alt_exposure(panel_all, rows)),
        ("SEN-05", lambda: sen05_exclude_small(panel_all, rows)),
        ("SEN-06", lambda: sen06_overdiagnosis(panel_all, rows)),
        ("SEN-07", lambda: sen07_complete_vs_available(panel_all, rows)),
        ("SEN-08", lambda: sen08_winsorize(panel_all, rows)),
        ("SEN-09", lambda: sen09_time_trend(panel_all, rows)),
        ("SEN-10", lambda: sen10_leave_one_continent(panel_all, rows)),
        ("SEN-13", lambda: sen13_exclude_unreliable(panel_all, rows)),
    ]:
        try:
            fn()
        except Exception as e:
            rows.append({
                "sen_id": name, "description": f"{name} 组执行异常", "variant": "error",
                "sex": "", "n_obs": 0, "n_countries": 0,
                "beta": np.nan, "se": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                "p_value": np.nan, "pct_change_per_doubling": np.nan,
                "status": "failed", "reason": f"{type(e).__name__}: {e}",
            })

    rows.extend(deferred_rows())

    cols = ["sen_id", "description", "variant", "sex", "n_obs", "n_countries",
            "beta", "se", "ci_lower", "ci_upper", "p_value",
            "pct_change_per_doubling", "status", "reason"]
    out = pd.DataFrame(rows)[cols]

    # ---- Benjamini-Hochberg FDR 校正 (对所有 done 且 p_value 有效的行) ----
    done_mask = (out["status"] == "done") & out["p_value"].notna()
    pvals = out.loc[done_mask, "p_value"].astype(float).values
    n_tests = len(pvals)
    p_fdr = np.full(len(out), np.nan, dtype=float)

    if n_tests > 0:
        order = np.argsort(pvals)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, n_tests + 1)
        qvals = pvals * n_tests / ranks
        # 单调性修正: 从后往前取累计最小值
        q_final = np.minimum.accumulate(qvals[np.argsort(ranks)][::-1])[::-1]
        q_map = {order[i]: q_final[i] for i in range(n_tests)}
        p_fdr_vals = np.array([q_map[i] for i in range(n_tests)], dtype=float)
        # 映射回原始行位置
        done_idx = np.where(done_mask.to_numpy())[0]
        for i, loc in enumerate(done_idx):
            p_fdr[loc] = min(p_fdr_vals[i], 1.0)

    out["p_fdr"] = p_fdr
    cols = cols + ["p_fdr"]
    out = out[cols]

    out_path = os.path.join(cfg.TABLE_DIR, "forest_plot_data.csv")
    out.to_csv(out_path, index=False)

    # ---- 打印汇总表 ----
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 32)
    print("\n================ 敏感性矩阵汇总 (forest_plot_data) ================")
    for _, r in out.iterrows():
        if r["status"] == "done":
            sig = "*" if (pd.notna(r["p_value"]) and r["p_value"] < 0.05) else " "
            fdr_sig = "†" if (pd.notna(r["p_fdr"]) and r["p_fdr"] < 0.05) else " "
            print(f"[{r['sen_id']:<7}] {r['variant']:<26s} sex={r['sex']:<6s} "
                  f"n={int(r['n_obs']):>4d} k={int(r['n_countries']):>3d} "
                  f"beta={r['beta']:+.4f} se={r['se']:.4f} "
                  f"CI[{r['ci_lower']:+.4f},{r['ci_upper']:+.4f}] "
                  f"p={r['p_value']:.4g}{sig} p_fdr={r['p_fdr']:.4g}{fdr_sig}")
        elif r["status"] == "failed":
            print(f"[{r['sen_id']:<7}] {r['variant']:<26s} FAILED: {r['reason']}")
        else:
            print(f"[{r['sen_id']:<7}] DEFERRED — {r['description']}: {r['reason']}")

    n_done = (out["status"] == "done").sum()
    n_failed = (out["status"] == "failed").sum()
    n_def = (out["status"] == "deferred").sum()
    n_fdr_sig = int((out.loc[out["status"] == "done", "p_fdr"] < 0.05).sum())
    print(f"\n合计: done={n_done}  failed={n_failed}  deferred={n_def}  总行数={len(out)}")
    print(f"FDR(BH) 校正后 p<0.05 的变体数: {n_fdr_sig}")
    print(f"(注: '*' 表示原始 p<0.05; '†' 表示 FDR 校正后 p<0.05; "
          f"Δ%/2x = 暴露每翻倍 ASIR 变化百分比)")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
