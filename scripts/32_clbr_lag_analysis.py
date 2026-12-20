"""
32_clbr_lag_analysis.py — Cl/Br-PAH 滞后效应敏感性分析

数据硬约束: Cl/Br-PAH 排放为 2018 单年静态截面 (Yueyao Yang et al. 2025),
无法构造真实暴露滞后 (lag10_15)。因此在数据允许范围内跑两类"滞后":

  A. 结果年 (前向) 滞后扫描: Cl/Br-2018 暴露 -> 各结果年的 ASIR
     (2018/2019/2020/2021, 即 exposure->outcome 间隔 0/1/2/3 年)。
     协变量固定取 2018 年 (与固定暴露同刻), 仅结果年变化。

  B. PM2.5 混杂滞后窗口敏感性: 在 Cl/Br-2018 暴露 + ASIR-2018 结局下,
     改变 PM2.5 协变量的滞后窗口 (当期 / lag0_5 / lag5_10 / lag10_15 / lag15_20)。
     PM2.5 具多年历史 (1994+), 这是本研究中唯一可行、有真实滞后维度的混杂。

输出:
  output/tables/table_clbr_lag_outcome_sweep.csv
  output/tables/table_clbr_lag_pm25_window.csv
  output/figures/Figure_clbr_lag_outcome_sweep.png
  output/figures/Figure_clbr_lag_pm25_window.png
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_BASE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_cfg", os.path.join(_BASE, "00_config.py"))
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

OUT = cfg.OUTPUT_DIR
TBL = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")

EXP_YEAR = 2018
SEX_LABEL = {"female": "F", "male": "M", "avg": "Both"}

# PM2.5 滞后窗口: 名称 -> (年界1, 年界2), 相对 EXP_YEAR, mean(pm25[min..max])
PM_WINDOWS = {
    "pm25_cur":     (2018, 2018),
    "pm25_lag0_5":  (2018, 2013),
    "pm25_lag5_10": (2013, 2008),
    "pm25_lag10_15": (2008, 2003),
    "pm25_lag15_20": (2003, 1998),
}
PM_LABEL = {
    "pm25_cur": "PM2.5 当期(2018)",
    "pm25_lag0_5": "PM2.5 lag0-5",
    "pm25_lag5_10": "PM2.5 lag5-10",
    "pm25_lag10_15": "PM2.5 lag10-15",
    "pm25_lag15_20": "PM2.5 lag15-20",
}
MAIN_PM = "pm25_lag10_15"
ALL_PM_WINDOWS = list(PM_WINDOWS.keys())


def load_emissions():
    em = pd.read_csv(os.path.join(OUT, "clbr_emissions_country.csv"), encoding="utf-8-sig")
    em.loc[em["country"].str.upper().str.strip().eq("COTE DA"), "iso3"] = "CIV"
    em["cl_percap_g"] = em["clbr_percap_g"] * em["cl_share"]
    em["br_percap_g"] = em["clbr_percap_g"] * em["br_share"]
    cols = ["iso3", "clbr_total_kg", "clbr_percap_g", "cl_percap_g", "br_percap_g"]
    return em[cols].drop_duplicates("iso3")


def base_country_frame():
    """每国一行: 2018 暴露 + 2018 协变量 + 全部 PM2.5 滞后窗。"""
    wb = pd.read_csv(os.path.join(OUT, "worldbank_covariates.csv"), encoding="utf-8-sig")
    wb18 = wb[wb["year"] == EXP_YEAR][
        ["iso3", "gdp_pcap_ppp", "urban_pct", "overweight_rate", "log_gdp"]
    ].drop_duplicates("iso3")

    # PM2.5 各滞后窗
    pm = wb[["iso3", "year", "pm25"]].dropna()
    pm_w = {}
    for name, (y1, y2) in PM_WINDOWS.items():
        lo, hi = min(y1, y2), max(y1, y2)
        sub = pm[pm["year"].between(lo, hi)]
        pm_w[name] = sub.groupby("iso3")["pm25"].mean()
    pm_df = pd.DataFrame(pm_w).reset_index()

    uhc = pd.read_csv(os.path.join(OUT, "who_uhc.csv"), encoding="utf-8-sig")
    uhc18 = uhc[uhc["year"] == EXP_YEAR][["iso3", "uhc_index"]].drop_duplicates("iso3")

    base = (load_emissions()
            .merge(wb18, on="iso3", how="left")
            .merge(pm_df, on="iso3", how="left")
            .merge(uhc18, on="iso3", how="left"))
    base = base.dropna(subset=["clbr_percap_g"])
    base["log2_clbr_percap"] = np.log2(base["clbr_percap_g"])
    base["log2_cl_percap"] = np.log2(base["cl_percap_g"])
    base["log2_br_percap"] = np.log2(base["br_percap_g"])
    return base


def asir_wide(year):
    """每国一行: log_asir_female / log_asir_male / log_asir_avg (该结果年)。"""
    a = pd.read_csv(os.path.join(OUT, "asir_country.csv"), encoding="utf-8-sig")
    a = a[a["year"] == year][["iso3", "sex", "asir"]]
    wide = a.pivot_table(index="iso3", columns="sex", values="asir", aggfunc="first").reset_index()
    for sex in ["female", "male"]:
        if sex in wide.columns:
            if wide[sex].isna().all():
                return None
            wide[f"log_asir_{sex}"] = np.log(wide[sex])
    wide["log_asir_avg"] = np.log(wide[["female", "male"]].mean(axis=1))
    return wide


def fit_ols(wide, ycol, exp_col="log2_clbr_percap", covs=None):
    import statsmodels.api as sm
    if covs is None:
        covs = ["log_gdp", "urban_pct", MAIN_PM, "uhc_index", "overweight_rate"]
    cols = ["iso3", ycol, exp_col] + covs
    sub = wide[cols].dropna()
    if len(sub) < 15 or sub[ycol].nunique() < 2:
        return None, len(sub), sub["iso3"].nunique()
    X = sm.add_constant(sub[[exp_col] + covs])
    mod = sm.OLS(sub[ycol], X).fit(cov_type="HC1")
    b = mod.params[exp_col]
    lo, hi = mod.conf_int().loc[exp_col]
    return (b, mod.bse[exp_col], lo, hi, mod.pvalues[exp_col]), len(sub), sub["iso3"].nunique()


def _row(res, n, ncc, **meta):
    if res is None:
        return None
    b, se, lo, hi, p = res
    return {
        **meta, "n_countries": ncc, "n_obs": n,
        "beta": b, "se": se, "ci_lower": lo, "ci_upper": hi,
        "p_value": p, "pct_per_doubling": (2 ** b - 1) * 100.0,
    }


# ===== A. 结果年 (前向) 滞后扫描 =====
def outcome_sweep():
    base = base_country_frame()
    rows = []
    for oy in [2018, 2019, 2020, 2021]:
        aw = asir_wide(oy)
        if aw is None:
            continue
        wide = base.merge(aw, on="iso3", how="inner")
        for sex, lab in SEX_LABEL.items():
            ycol = {"female": "log_asir_female", "male": "log_asir_male",
                    "avg": "log_asir_avg"}[sex]
            res, n, ncc = fit_ols(wide, ycol)
            r = _row(res, n, ncc,
                     outcome_year=oy, outcome_label=f"expo2018->ASIR{oy}",
                     lag_years=oy - EXP_YEAR, sex=lab)
            if r:
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TBL, "table_clbr_lag_outcome_sweep.csv"), index=False)
    print("\n=== A. 结果年(前向)滞后扫描: Cl/Br-2018 暴露 vs 各年 ASIR ===")
    print(out.round(4).to_string(index=False))
    return out


# ===== B. PM2.5 混杂滞后窗口敏感性 =====
def pm25_window_sensitivity():
    base = base_country_frame()
    aw = asir_wide(EXP_YEAR)
    wide0 = base.merge(aw, on="iso3", how="inner")
    rows = []
    for pm_name in ALL_PM_WINDOWS:
        covs = ["log_gdp", "urban_pct", pm_name, "uhc_index", "overweight_rate"]
        for sex, lab in SEX_LABEL.items():
            ycol = {"female": "log_asir_female", "male": "log_asir_male",
                    "avg": "log_asir_avg"}[sex]
            res, n, ncc = fit_ols(wide0, ycol, covs=covs)
            r = _row(res, n, ncc,
                     pm_window=pm_name, pm_label=PM_LABEL[pm_name], sex=lab)
            if r:
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TBL, "table_clbr_lag_pm25_window.csv"), index=False)
    print("\n=== B. PM2.5 混杂滞后窗口敏感性: Cl/Br-2018 暴露 + ASIR-2018 ===")
    print(out.round(4).to_string(index=False))
    return out


# ===== 图 =====
PM_LABEL_EN = {
    "pm25_cur": "PM2.5 current (2018)",
    "pm25_lag0_5": "PM2.5 lag0-5",
    "pm25_lag5_10": "PM2.5 lag5-10",
    "pm25_lag10_15": "PM2.5 lag10-15",
    "pm25_lag15_20": "PM2.5 lag15-20",
}


def plot_figs(sweep, pm25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"F": "#d62728", "M": "#1f77b4", "Both": "#55a868"}
    YLAB = "adjusted beta  (log ASIR per log2 Cl-Br per-capita)"

    # 图A: 结果年扫描
    fig, ax = plt.subplots(figsize=(8, 5))
    for sex in ["F", "M", "Both"]:
        sub = sweep[sweep["sex"] == sex].sort_values("lag_years")
        if sub.empty:
            continue
        ax.errorbar(sub["lag_years"], sub["beta"],
                    yerr=[sub["beta"] - sub["ci_lower"], sub["ci_upper"] - sub["beta"]],
                    fmt="o-", capsize=3, color=colors[sex], label=sex)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("lag (exposure 2018 -> outcome year), years")
    ax.set_ylabel(YLAB)
    ax.set_title("Cl/Br-PAH 2018 exposure vs ASIR: outcome-year (forward) lag sweep\n"
                 "(2018 covariates fixed; only outcome year varies)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Figure_clbr_lag_outcome_sweep.png"), dpi=200)
    plt.close(fig)

    # 图B: PM2.5 窗口
    order = {k: i for i, k in enumerate(ALL_PM_WINDOWS)}
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ALL_PM_WINDOWS))
    width = 0.26
    for i, sex in enumerate(["F", "M", "Both"]):
        sub = pm25[pm25["sex"] == sex].sort_values(by="pm_window", key=lambda s: s.map(order))
        if sub.empty:
            continue
        pos = x + (i - 1) * width
        ax.errorbar(pos, sub["beta"],
                    yerr=[sub["beta"] - sub["ci_lower"], sub["ci_upper"] - sub["beta"]],
                    fmt="o", capsize=3, color=colors[sex], label=sex)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([PM_LABEL_EN[k] for k in ALL_PM_WINDOWS], rotation=20, ha="right")
    ax.set_ylabel(YLAB)
    ax.set_title("Cl/Br-PAH 2018 exposure + ASIR-2018 outcome:\n"
                 "PM2.5 confounder lag-window sensitivity")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Figure_clbr_lag_pm25_window.png"), dpi=200)
    plt.close(fig)

    print("Saved: Figure_clbr_lag_outcome_sweep.png / Figure_clbr_lag_pm25_window.png")


def main():
    cfg.ensure_dirs()
    os.makedirs(TBL, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    sweep = outcome_sweep()
    pm25 = pm25_window_sensitivity()
    try:
        plot_figs(sweep, pm25)
    except Exception as e:  # noqa: BLE001
        print(f"图绘制失败: {e}")


if __name__ == "__main__":
    main()
