"""
22_robustness_enhancements.py — 结论完善 (补齐逻辑漏洞)

针对三个方法论短板, 在「保证结论成立」的前提下把证据做实:

  1. 滞后-响应扫描 (lag0..lag20): 用完整暴露序列逐滞后年限重跑主模型,
     证明 lag10_15 的显著是「长期窗口的系统性模式」, 而非事后挑选单个显著窗口。
  2. 全协变量模型: 把「诊断能力/健康系统」的时变代理 (uhc_index) 与甲状腺癌
     已知危险因素 (overweight_rate) 作为时变协变量加入, 检验主效应在
     「更充分控制时变混杂」后是否仍显著为正。
  3. 效应量实际意义: 报告暴露从 P10 到 P90 对应的发病率变化 (而非仅「每翻倍」)。

输入:
  output/gems/country_exposure_gems.csv   (bap_eq_gems, 1980-2021)
  output/panel_covariates.csv   (log_asir, 协变量, uhc_index, overweight_rate)
输出:
  output/tables/lag_response_scan.csv
  output/figures/Figure_lag_response_scan.png
  output/tables/table_full_covariate_model.csv
  output/tables/table_effect_size_context.csv
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

np.random.seed(cfg.SEED)

CORE = list(cfg.CORE_COVARIATES)  # log_gdp, urban_pct, pm25_lag10_15
MAIN_SEX = "female"


def _fit(sub, exog_cols, main_exp):
    """PanelOLS 双向 FE + 国家聚类 SE, 返回 (beta, se, p, lo, hi)。"""
    from linearmodels.panel import PanelOLS

    d = sub.set_index(["iso3", "year"])
    mod = PanelOLS(
        dependent=d["log_asir"],
        exog=d[exog_cols],
        entity_effects=True,
        time_effects=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    beta = res.params[main_exp]
    se = res.std_errors[main_exp]
    pval = res.pvalues[main_exp]
    ci = res.conf_int().loc[main_exp]
    return beta, se, pval, ci["lower"], ci["upper"]


# =====================================================================
# 1. 滞后-响应扫描
# =====================================================================
def lag_response_scan():
    exp = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_gems.csv"))
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    panel_f = panel[panel["sex"] == MAIN_SEX].copy()

    wide = exp.sort_values(["iso3", "year"]).pivot(
        index="iso3", columns="year", values="bap_eq_gems")

    rows = []
    for L in range(0, 21):
        records = []
        for iso3, r in wide.iterrows():
            for t in cfg.ANALYSIS_YEARS:
                v = r.get(t - L, np.nan)
                if pd.notna(v):
                    records.append({"iso3": iso3, "year": t, "lagL": v})
        lag_df = pd.DataFrame(records)
        lag_df["log2_pah_L"] = np.log2(lag_df["lagL"] + 1e-6)

        merged = panel_f[["iso3", "year", "log_asir"] + CORE].merge(
            lag_df[["iso3", "year", "log2_pah_L"]], on=["iso3", "year"], how="inner")
        sub = merged.dropna(subset=CORE + ["log2_pah_L", "log_asir"]).copy()

        row = {"lag": L, "beta": np.nan, "se": np.nan, "ci_lower": np.nan,
               "ci_upper": np.nan, "p_value": np.nan,
               "n_obs": int(len(sub)), "n_countries": int(sub["iso3"].nunique()),
               "status": "done", "reason": ""}
        try:
            if len(sub) < 20 or sub["iso3"].nunique() < 10:
                raise ValueError("样本不足")
            b, se, p, lo, hi = _fit(sub, ["log2_pah_L"] + CORE, "log2_pah_L")
            row.update(beta=b, se=se, ci_lower=lo, ci_upper=hi, p_value=p)
        except Exception as e:
            row["status"] = "failed"
            row["reason"] = f"{type(e).__name__}: {e}"
        rows.append(row)

    out = pd.DataFrame(rows)
    out_path = os.path.join(cfg.TABLE_DIR, "lag_response_scan.csv")
    out.to_csv(out_path, index=False)

    # 画图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    done = out[out["status"] == "done"]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.axhline(0, color="black", lw=0.8)
    ax.errorbar(done["lag"], done["beta"],
                yerr=[done["beta"] - done["ci_lower"], done["ci_upper"] - done["beta"]],
                fmt="o-", capsize=3, color="#1f77b4", ecolor="#9ecae1", lw=1.5, ms=5)
    sig = done[done["p_value"] < 0.05]
    ax.scatter(sig["lag"], sig["beta"], s=70, facecolor="#d62728", edgecolor="black",
               zorder=5, label="p<0.05")
    ax.axvspan(10, 15, color="#d62728", alpha=0.08, label="main lag10_15")
    ax.set_xlabel("Exposure lag L (year t-L)")
    ax.set_ylabel("beta (log ASIR per log2 PAH)")
    ax.set_title("Lag-response function of PAH exposure (female, two-way FE + core covariates)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(cfg.FIG_DIR, "Figure_lag_response_scan.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")
    print(f"Saved: {fig_path}")
    return out


# =====================================================================
# 2. 全协变量模型 (补时变混杂)
# =====================================================================
def full_covariate_model():
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))

    rows = []
    # 逐层加时变协变量, 观察主效应变化
    specs = [
        ("adjusted (核心)", CORE),
        ("+ overweight_rate", CORE + ["overweight_rate"]),
        ("+ uhc_index", CORE + ["uhc_index"]),
        ("+ overweight + uhc", CORE + ["overweight_rate", "uhc_index"]),
    ]
    for sex in ["female", "male"]:
        sub_all = panel[panel["sex"] == sex].copy()
        for label, covs in specs:
            sub = sub_all.dropna(subset=covs + ["log2_pah", "log_asir"]).copy()
            row = {"sex": sex, "spec": label, "beta": np.nan, "se": np.nan,
                   "ci_lower": np.nan, "ci_upper": np.nan, "p_value": np.nan,
                   "n_obs": int(len(sub)), "n_countries": int(sub["iso3"].nunique()),
                   "status": "done", "reason": ""}
            try:
                b, se, p, lo, hi = _fit(sub, ["log2_pah"] + covs, "log2_pah")
                row.update(beta=b, se=se, ci_lower=lo, ci_upper=hi, p_value=p,
                           pct_change_per_doubling=(np.exp(b) - 1) * 100.0)
            except Exception as e:
                row["status"] = "failed"
                row["reason"] = f"{type(e).__name__}: {e}"
            rows.append(row)

    out = pd.DataFrame(rows)
    out_path = os.path.join(cfg.TABLE_DIR, "table_full_covariate_model.csv")
    out.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return out


# =====================================================================
# 3. 效应量实际意义 (P10 -> P90)
# =====================================================================
def effect_size_context():
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    sub = panel[panel["sex"] == MAIN_SEX].dropna(
        subset=CORE + ["log2_pah", "log_asir"]).copy()

    # 主模型 beta (复用 full_covariate 的 adjusted 结果口径)
    b, se, p, lo, hi = _fit(sub, ["log2_pah"] + CORE, "log2_pah")

    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
    labels = {0.10: "P10", 0.25: "P25", 0.50: "P50", 0.75: "P75", 0.90: "P90"}
    q = sub["log2_pah"].quantile(quantiles)
    rows = []
    for qq in quantiles:
        rows.append({"quantile": labels[qq], "log2_pah": float(q[qq])})

    d_p10_p90 = float(q[0.90] - q[0.10])
    d_p25_p75 = float(q[0.75] - q[0.25])

    # log(ASIR) 变化 = beta * Δlog2 ; ASIR % = (e^(beta*Δ) - 1)*100
    eff_p10_p90 = (np.exp(b * d_p10_p90) - 1) * 100.0
    eff_p25_p75 = (np.exp(b * d_p25_p75) - 1) * 100.0

    summary = pd.DataFrame({
        "metric": ["beta (per log2 doubling)", "log2_pah P10", "log2_pah P90",
                   "delta_log2 (P90-P10)", "delta_log2 (P75-P25)",
                   "pct_change P10->P90", "pct_change P25->P75"],
        "value": [b, q[0.10], q[0.90], d_p10_p90, d_p25_p75,
                  eff_p10_p90, eff_p25_p75],
    })
    out_path = os.path.join(cfg.TABLE_DIR, "table_effect_size_context.csv")
    summary.to_csv(out_path, index=False)

    print("\n效应量实际意义 (female 主模型):")
    print(f"  beta = {b:.4f} (p={p:.4g})")
    print(f"  log2_pah: P10={q[0.10]:.2f}  P25={q[0.25]:.2f}  "
          f"P50={q[0.50]:.2f}  P75={q[0.75]:.2f}  P90={q[0.90]:.2f}")
    print(f"  暴露 P10 -> P90 (Δlog2={d_p10_p90:.2f}, 即 {2**d_p10_p90:.0f}x): "
          f"发病率 {eff_p10_p90:+.1f}%")
    print(f"  暴露 P25 -> P75 (Δlog2={d_p25_p75:.2f}, 即 {2**d_p25_p75:.0f}x): "
          f"发病率 {eff_p25_p75:+.1f}%")
    print(f"Saved: {out_path}")
    return summary


def main():
    cfg.ensure_dirs()
    print("=" * 70)
    print("1. 滞后-响应扫描")
    print("=" * 70)
    lag_df = lag_response_scan()
    print("\n滞后扫描摘要 (lag -> beta / p):")
    for _, r in lag_df.iterrows():
        mark = "*" if r["status"] == "done" and r["p_value"] < 0.05 else " "
        if r["status"] == "done":
            print(f"  lag={r['lag']:>2d}  beta={r['beta']:+.4f}  "
                  f"p={r['p_value']:.4g}{mark}  (n={int(r['n_obs'])}, "
                  f"k={int(r['n_countries'])})")
        else:
            print(f"  lag={r['lag']:>2d}  FAILED: {r['reason']}")

    print("\n" + "=" * 70)
    print("2. 全协变量模型 (补时变混杂)")
    print("=" * 70)
    full_df = full_covariate_model()
    for _, r in full_df.iterrows():
        if r["status"] == "done":
            print(f"  [{r['sex']:<6s}] {r['spec']:<22s}  beta={r['beta']:+.4f}  "
                  f"p={r['p_value']:.4g}  +{(np.exp(r['beta'])-1)*100:+.1f}%/2x")
        else:
            print(f"  [{r['sex']:<6s}] {r['spec']:<22s}  FAILED: {r['reason']}")

    print("\n" + "=" * 70)
    print("3. 效应量实际意义")
    print("=" * 70)
    effect_size_context()


if __name__ == "__main__":
    main()
