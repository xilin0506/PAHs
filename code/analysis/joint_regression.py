"""
joint_regression.py — 非甲基 BaP_eq 与甲基 methyl_total 的联合(互校正)分析

目的: 检验两类 PAH (非甲基/母体 vs 甲基) 在互相校正后是否各自独立贡献于甲状腺癌发病。
模型: log(ASIR) = β1·log2_pah + β2·log2_methyl + γ·协变量 + 国家FE + 年份FE + ε

同时报告:
  - Spearman 相关矩阵 (log2_pah / log2_methyl / log2_all40)
  - 各暴露的 VIF (多重共线性诊断, 基于相关矩阵逆对角线)
  - 互校正模型结果 (女性/男性, crude / adjusted / adjusted_obesity)

输入: output/panel_covariates.csv
输出: output/tables/table_joint_corr.csv
      output/tables/table_joint_results.csv
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_cfg_path = os.path.join(_BASE, "config.py")
_cfg_spec = importlib.util.spec_from_file_location("_cfg", _cfg_path)
cfg = importlib.util.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(cfg)

COVARIATES = list(cfg.CORE_COVARIATES)   # [log_gdp, urban_pct, pm25_lag10_15]
CONFOUNDER = "overweight_rate"
EXPOSURES = ["log2_pah", "log2_methyl"]


def fit_joint(sub: pd.DataFrame, exog_cols):
    """双向 FE + 国家聚类 SE; 返回两个暴露的估计 dict。"""
    from linearmodels.panel import PanelOLS
    d = sub.set_index(["iso3", "year"])
    mod = PanelOLS(dependent=d["log_asir"], exog=d[exog_cols],
                   entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    out = {}
    for exp in EXPOSURES:
        beta = res.params[exp]
        se = res.std_errors[exp]
        pval = res.pvalues[exp]
        ci = res.conf_int().loc[exp]
        out[exp] = dict(beta=beta, se=se, p_value=pval,
                        ci_lower=ci["lower"], ci_upper=ci["upper"])
    return out


def vif_from_corr(df: pd.DataFrame) -> dict:
    """标准化变量下的 VIF = 相关矩阵逆矩阵的对角线。"""
    corr = np.corrcoef(df.values, rowvar=False)
    diag = np.diag(np.linalg.inv(corr))
    return dict(zip(df.columns, diag))


def main():
    cfg.ensure_dirs()
    panel = pd.read_csv(os.path.join(cfg.PANEL_DIR, "panel_covariates.csv"))

    # 1) 相关性 + VIF (两暴露互校正前的共线性诊断)
    corr_df = panel[["log2_pah", "log2_methyl", "log2_all40"]].corr(method="spearman")
    corr_df.to_csv(os.path.join(cfg.OUTPUT_DIR, "tables", "table_joint_corr.csv"))
    print("=== Spearman 相关 ===")
    print(corr_df.round(3))

    vif_df = panel[EXPOSURES + COVARIATES].dropna()
    vif_vals = vif_from_corr(vif_df[EXPOSURES])
    print("=== VIF (log2_pah / log2_methyl) ===")
    for k, v in vif_vals.items():
        print(f"  {k}: {v:.2f}")
    pd.DataFrame([{"exposure": k, "vif": v} for k, v in vif_vals.items()]).to_csv(
        os.path.join(cfg.OUTPUT_DIR, "tables", "table_joint_vif.csv"), index=False)

    # 2) 互校正模型
    has_overweight = CONFOUNDER in panel.columns
    rows = []
    for sex in ["female", "male"]:
        sub_all = panel[panel["sex"] == sex].copy()
        sub_cc = sub_all.dropna(subset=COVARIATES + EXPOSURES + ["log_asir"]).copy()

        specs = [("crude", EXPOSURES),
                 ("adjusted", EXPOSURES + COVARIATES)]
        if has_overweight:
            specs.append(("adjusted_obesity", EXPOSURES + COVARIATES + [CONFOUNDER]))

        for label, exog in specs:
            sub = sub_cc.dropna(subset=exog).copy()
            res = fit_joint(sub, exog)
            for exp in EXPOSURES:
                r = res[exp]
                rows.append({
                    "sex": sex, "model": label, "exposure": exp,
                    "n_obs": len(sub), "n_countries": sub["iso3"].nunique(),
                    "beta": r["beta"], "se": r["se"],
                    "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
                    "p_value": r["p_value"],
                    "pct_change_per_doubling": (np.exp(r["beta"]) - 1) * 100.0,
                })
                print(f"  [{sex}/{label}/{exp}] beta={r['beta']:+.4f} "
                      f"p={r['p_value']:.4g} "
                      f"exp(b)-1={(np.exp(r['beta'])-1)*100:+.2f}%")

    pd.DataFrame(rows).to_csv(
        os.path.join(cfg.OUTPUT_DIR, "tables", "table_joint_results.csv"), index=False)
    print("Saved: table_joint_corr.csv / table_joint_vif.csv / table_joint_results.csv")


if __name__ == "__main__":
    main()
