"""
31_clbr_crosssection_analysis.py — Cl/Br-PAH 2018 空间横截面数据集构建 + 回归

数据出处: Yueyao Yang et al., 2025 (基准=2018)
  national emissions: Figure 4a (kg), per capita: Figure 4c (g/cap)
  Cl:Br share: Figure 3 (per-source), 用于拆分 Cl-PAH / Br-PAH

暴露口径 (均对数):
  log2_clbr_percap  — Cl/Br-PAH 人均 (g/cap) [主]
  log2_clbr_total   — Cl/Br-PAH 总量排放 (kg)
  log2_cl_percap / log2_br_percap — 拆分后的 Cl / Br 人均

结局: 2018 ASIR (female / male, 及两性平均)
模型: 空间横截面 OLS + HC1 稳健 SE; RCS 非线性检验 (4 节点)
输出:
  output/clbr_cross_section.csv
  output/tables/table_clbr_results.csv / table_clbr_rcs.csv / table_clbr_n.txt
  output/figures/Figure_clbr_cross_section.png / Figure_clbr_rcs.png
"""
import os
import re
import importlib.util

import numpy as np
import pandas as pd

_BASE = os.path.dirname(os.path.abspath(__file__))
_cfg_path = os.path.join(_BASE, "00_config.py")
_spec = importlib.util.spec_from_file_location("_cfg", _cfg_path)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

_fe07_path = os.path.join(_BASE, "07_fe_adjusted.py")
_fe07_spec = importlib.util.spec_from_file_location("_fe07", _fe07_path)
fe07 = importlib.util.module_from_spec(_fe07_spec)
_fe07_spec.loader.exec_module(fe07)

OUT = cfg.OUTPUT_DIR
TBL = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")

YEAR = 2018

COVARIATES = ["log_gdp", "urban_pct", "pm25_lag10_15", "uhc_index", "overweight_rate"]
KNOT_Q = list(cfg.RCS_KNOT_QUANTILES)  # (0.05, 0.35, 0.65, 0.95)


def construct():
    """构建 2018 空间横截面数据集。"""
    # 排放
    em = pd.read_csv(os.path.join(OUT, "clbr_emissions_country.csv"),
                     encoding="utf-8-sig")
    # 修正 COTE DA -> CIV (源文件名称被截断, 对应 Côte d'Ivoire)
    em.loc[em["country"].str.upper().str.strip().eq("COTE DA"), "iso3"] = "CIV"

    # 拆分 Cl / Br (仅使用 Figure 3 分源算出的真实占比; 无分源数据的国家该指标置缺失, 不兜底)
    em["cl_share"] = em["cl_share"]  # 保留 NaN (无 Figure 3 分源数据的国家)
    em["br_share"] = em["br_share"]
    em["clbr_total_kg"] = em["clbr_total_kg"].fillna(np.nan)
    em["clbr_percap_g"] = em["clbr_percap_g"].fillna(np.nan)
    em["cl_percap_g"] = em["clbr_percap_g"] * em["cl_share"]
    em["br_percap_g"] = em["clbr_percap_g"] * em["br_share"]
    em["cl_total_kg"] = em["clbr_total_kg"] * em["cl_share"]
    em["br_total_kg"] = em["clbr_total_kg"] * em["br_share"]

    keep_em = em[["iso3", "country", "clbr_total_kg", "clbr_percap_g",
                  "cl_total_kg", "br_total_kg", "cl_percap_g", "br_percap_g",
                  "cl_share", "br_share"]].drop_duplicates("iso3")

    # ASIR 2018
    asir = pd.read_csv(os.path.join(OUT, "asir_country.csv"),
                       encoding="utf-8-sig")
    asir18 = asir[asir["year"] == YEAR].copy()
    asir18 = asir18.rename(columns={"asir": "asir_sex"})

    # World Bank: 当期 log_gdp / urban_pct (与主项目一致), pm25 用滞后 10-15 年均值
    wb = pd.read_csv(os.path.join(OUT, "worldbank_covariates.csv"),
                     encoding="utf-8-sig")
    wb18 = wb[wb["year"] == YEAR][
        ["iso3", "gdp_pcap_ppp", "urban_pct",
         "smoking_rate", "overweight_rate", "log_gdp"]].drop_duplicates("iso3")

    # pm25_lag10_15[c, 2018] = mean(pm25[c, 2003..2008])  (与 03_build_panel 同窗口)
    lag_lo, lag_hi = cfg.LAG  # (10, 15)
    pm = wb[["iso3", "year", "pm25"]].dropna()
    pm = pm[pm["year"].between(YEAR - lag_hi, YEAR - lag_lo)]
    pm_lag = pm.groupby("iso3")["pm25"].mean().rename("pm25_lag10_15").reset_index()
    wb18 = wb18.merge(pm_lag, on="iso3", how="left")

    # UHC 2018
    uhc = pd.read_csv(os.path.join(OUT, "who_uhc.csv"), encoding="utf-8-sig")
    uhc18 = uhc[uhc["year"] == YEAR][["iso3", "uhc_index"]].drop_duplicates("iso3")

    df = keep_em.merge(asir18, on="iso3", how="left")
    df = df.merge(wb18, on="iso3", how="left")
    df = df.merge(uhc18, on="iso3", how="left")

    # 两性平均 (国家层面综合 ASIR) 与 log 变换
    df["asir_avg"] = df.groupby("iso3")["asir_sex"].transform("mean")
    df["log_asir_female"] = df["sex"].map(lambda s: None)
    df.to_csv(os.path.join(OUT, "clbr_cross_section_raw.csv"),
              index=False, encoding="utf-8-sig")
    return df


def prepare(df):
    """返回 dict: sex_key -> 宽表 (一行一国, 含 log_asir)。"""
    sex_map = {"female": "female", "male": "male"}
    out = {}
    asir_col = {"female": "asir_sex", "male": "asir_sex"}
    # 宽表: 每行一个国家, 按 sex 展开
    wide = df.pivot_table(index="iso3", columns="sex",
                          values="asir_sex", aggfunc="first").reset_index()
    wide = wide.merge(df.drop_duplicates("iso3")[
        ["iso3", "clbr_percap_g", "clbr_total_kg", "cl_percap_g", "br_percap_g",
         "log_gdp", "urban_pct", "pm25_lag10_15", "uhc_index", "overweight_rate",
         "smoking_rate", "country"]], on="iso3", how="left")
    for sex in ["female", "male"]:
        if sex in wide.columns:
            wide[f"log_asir_{sex}"] = np.log(wide[sex])
    wide["log_asir_avg"] = np.log(wide[["female", "male"]].mean(axis=1))

    # 暴露 log2
    for s, name in [("clbr_percap_g", "log2_clbr_percap"),
                    ("clbr_total_kg", "log2_clbr_total"),
                    ("cl_percap_g", "log2_cl_percap"),
                    ("br_percap_g", "log2_br_percap")]:
        wide[name] = np.log2(wide[s])
    return wide


def fit_ols(wide, ycol, exp_cols, covs, robust="HC1"):
    """单国横截面 OLS, 返回主暴露系数/SE/P/CI。"""
    cols = [ycol] + exp_cols + covs
    sub = wide[["iso3"] + cols].dropna()
    if len(sub) < 15:
        return None, len(sub), sub["iso3"].nunique()
    import statsmodels.api as sm
    X = sm.add_constant(sub[exp_cols + covs])
    Y = sub[ycol]
    mod = sm.OLS(Y, X).fit(cov_type=robust)
    main_exp = exp_cols[0]
    return (mod, len(sub), sub["iso3"].nunique())


def plot_figures(wide):
    """生成横截面散点/拟合图 与 RCS 非线性图 (Agg 后端)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm

    exp = "log2_clbr_percap"
    out_cols = [("male", "Male"), ("avg", "Both sexes")]

    # --- 图1: 横截面散点 + 调整后拟合线 ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (sex, sex_label) in zip(axes, out_cols):
        ycol = {"male": "log_asir_male", "avg": "log_asir_avg"}[sex]
        sub = wide[["iso3", exp, ycol] + COVARIATES].dropna()
        ax.scatter(sub[exp], sub[ycol], s=18, alpha=0.6, color="#2c7fb8")
        X = sm.add_constant(sub[[exp] + COVARIATES])
        mod = sm.OLS(sub[ycol], X).fit(cov_type="HC1")
        xr = np.linspace(sub[exp].min(), sub[exp].max(), 200)
        xmean = sub[COVARIATES].mean()
        xr_df = pd.DataFrame({c: xmean[c] for c in COVARIATES}, index=range(len(xr)))
        xr_df[exp] = xr
        xr_df["const"] = 1.0
        pred = mod.predict(xr_df[["const", exp] + COVARIATES])
        ax.plot(xr, pred, color="#d95f02", lw=2, label="Adjusted log-linear")
        ax.set_xlabel(r"Cl/Br-PAH per capita, log$_2$(g/cap)")
        ax.set_ylabel(f"log ASIR ({sex_label})")
        ax.set_title(f"{sex_label}  (n={len(sub)})")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Figure_clbr_cross_section.png"), dpi=200)
    plt.close(fig)

    # --- 图2: RCS 非线性曲线 (4 节点) ---
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (sex, sex_label) in zip(axes, [("female", "Female"),
                                           ("male", "Male"),
                                           ("avg", "Both sexes")]):
        ycol = {"female": "log_asir_female", "male": "log_asir_male",
                "avg": "log_asir_avg"}[sex]
        sub = wide[["iso3", ycol, exp] + COVARIATES].dropna()
        if len(sub) < 20:
            ax.axis("off")
            continue
        knots = np.quantile(sub[exp].values, KNOT_Q)
        n_spline = len(KNOT_Q) - 2
        spline_cols = [f"rcs_s{i+1}" for i in range(n_spline)]
        d = sub.copy()
        basis = fe07.rcs_basis(sub[exp].values, knots)
        for i, col in enumerate(spline_cols):
            d[col] = basis[:, i]
        X = sm.add_constant(d[[exp] + spline_cols + COVARIATES])
        mod = sm.OLS(d[ycol], X).fit(cov_type="HC1")
        # 预测曲线
        xr = np.linspace(sub[exp].min(), sub[exp].max(), 200)
        xmean = sub[COVARIATES].mean()
        xr_df = pd.DataFrame({c: xmean[c] for c in COVARIATES}, index=range(len(xr)))
        xr_df[exp] = xr
        xr_basis = fe07.rcs_basis(xr, knots)
        for i, col in enumerate(spline_cols):
            xr_df[col] = xr_basis[:, i]
        xr_df["const"] = 1.0
        pred = mod.predict(xr_df[["const", exp] + spline_cols + COVARIATES])
        ax.plot(xr, pred, color="#1b9e77", lw=2)
        # 线性参考线
        lin = sm.OLS(d[ycol], sm.add_constant(d[[exp] + COVARIATES])).fit(cov_type="HC1")
        lin_xr = pd.DataFrame({c: xmean[c] for c in COVARIATES}, index=range(len(xr)))
        lin_xr[exp] = xr
        lin_xr["const"] = 1.0
        ax.plot(xr, lin.predict(lin_xr[["const", exp] + COVARIATES]),
                color="grey", lw=1.2, ls="--", label="Linear")
        ax.set_xlabel(r"log$_2$(g/cap)")
        ax.set_ylabel(f"log ASIR ({sex_label})")
        ax.set_title(f"{sex_label} (n={len(d)})")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Figure_clbr_rcs.png"), dpi=200)
    plt.close(fig)


def main():
    cfg.ensure_dirs()
    os.makedirs(TBL, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    df = construct()
    wide = prepare(df)

    print("=== 2018 空间横截面 可匹配规模 ===")
    print(f"  总国家(含排放): {wide['iso3'].nunique()}")
    print(f"  有 ASIR: {wide[['female','male']].notna().any(axis=1).sum()}")
    print(f"  有 log_gdp: {wide['log_gdp'].notna().sum()}")
    print(f"  有 pm25_lag10_15: {wide['pm25_lag10_15'].notna().sum()}")
    print(f"  有 uhc: {wide['uhc_index'].notna().sum()}")
    print(f"  有 overweight: {wide['overweight_rate'].notna().sum()}")

    # ---------------- 结果表 ----------------
    results = []
    rcs_rows = []

    # 主暴露口径
    exps = [
        ("log2_clbr_percap", "Cl/Br-PAH 人均 (g/cap) 每翻倍"),
        ("log2_clbr_total", "Cl/Br-PAH 总量 (kg) 每翻倍"),
        ("log2_cl_percap", "Cl-PAH 人均 (g/cap) 每翻倍"),
        ("log2_br_percap", "Br-PAH 人均 (g/cap) 每翻倍"),
    ]
    outcomes = [("female", "F"), ("male", "M"), ("avg", "Both")]

    for exp, label in exps:
        for sex, sex_label in outcomes:
            ycol = {"female": "log_asir_female", "male": "log_asir_male",
                    "avg": "log_asir_avg"}[sex]
            if wide[ycol].notna().sum() < 10:
                continue
            for model, covs in [("crude", []), ("adjusted", COVARIATES)]:
                res, n, ncc = fit_ols(wide, ycol, [exp], covs)
                if res is None:
                    continue
                beta = res.params[exp]
                se = res.bse[exp]
                pval = res.pvalues[exp]
                lo, hi = res.conf_int().loc[exp]
                results.append({
                    "sex": sex_label, "exposure": exp, "exposure_label": label,
                    "model": model, "n_countries": ncc, "n_obs": n,
                    "beta": beta, "se": se, "ci_lower": lo, "ci_upper": hi,
                    "p_value": pval,
                    "pct_inc_per_doubling": (2 ** beta - 1) * 100.0,
                    "r2": res.rsquared})
                print(f"  [{sex}/{exp}/{model}] n={n} beta={beta:.4f} "
                      f"p={pval:.4g} %/doubling={(2**beta-1)*100:+.1f}%")

    pd.DataFrame(results).to_csv(
        os.path.join(TBL, "table_clbr_results.csv"), index=False)

    # ---------------- RCS 非线性 (主口径: 人均) ----------------
    for sex, sex_label in outcomes:
        ycol = {"female": "log_asir_female", "male": "log_asir_male",
                "avg": "log_asir_avg"}[sex]
        exp = "log2_clbr_percap"
        sub = wide[["iso3"] + [ycol, exp] + COVARIATES].dropna()
        if len(sub) < 20:
            continue
        knots = np.quantile(sub[exp].values, KNOT_Q)
        basis = fe07.rcs_basis(sub[exp].values, knots)
        n_spline = len(KNOT_Q) - 2
        spline_cols = [f"rcs_s{i+1}" for i in range(n_spline)]
        d = sub.copy()
        for i, col in enumerate(spline_cols):
            d[col] = basis[:, i]
        import statsmodels.api as sm
        X = sm.add_constant(d[[exp] + spline_cols + COVARIATES])
        res = sm.OLS(d[ycol], X).fit(cov_type="HC1")
        # 非线性联合检验 (spline 系数)
        nl_stat, nl_p = None, None
        try:
            from scipy import stats as st
            # Wald test: 所有 spline 系数 = 0
            idx = [list(X.columns).index(c) for c in spline_cols]
            b = res.params.values[idx]
            V = res.cov_params().values[np.ix_(idx, idx)]
            nl_stat = float(b @ np.linalg.inv(V) @ b)
            nl_p = float(st.chi2.sf(nl_stat, len(idx)))
        except Exception as e:  # noqa: BLE001
            print(f"  RCS Wald 失败 {sex}: {e}")
        rcs_rows.append({
            "sex": sex_label, "n_countries": d["iso3"].nunique(),
            "n_obs": len(d),
            "linear_beta": res.params[exp],
            "linear_p": res.pvalues[exp],
            "nonlinear_wald_stat": nl_stat,
            "nonlinear_df": len(spline_cols),
            "nonlinear_p_value": nl_p,
            "conclusion": "nonlinear" if (nl_p is not None and nl_p < 0.05)
                          else "linear"})
        print(f"  [RCS {sex}] n={len(d)} nonlinear p={nl_p}")

    pd.DataFrame(rcs_rows).to_csv(
        os.path.join(TBL, "table_clbr_rcs.csv"), index=False)

    # 保存分析宽表
    wide.to_csv(os.path.join(OUT, "clbr_cross_section.csv"),
                index=False, encoding="utf-8-sig")

    try:
        plot_figures(wide)
        print("Saved: Figure_clbr_cross_section.png / Figure_clbr_rcs.png")
    except Exception as e:  # noqa: BLE001
        print(f"图绘制失败: {e}")

    print("\nSaved: clbr_cross_section.csv / table_clbr_results.csv / table_clbr_rcs.csv")


if __name__ == "__main__":
    main()
