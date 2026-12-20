"""
methyl_regression.py — 甲基 PAH 总量暴露 (log2_methyl) 的平行时空关联

与主暴露 (非甲基 30 种 BaP_eq) 完全相同的建模设定:
  双向固定效应 (国家 FE + 年份 FE) + 国家聚类 SE
  协变量: log_gdp, urban_pct, pm25_lag10_15 (与 07 主回归一致)
  结局: log_asir (female / male)
  RCS 非线性检验 (4 节点, Harrell 分位)

输入: output/panel_covariates.csv (含 log2_methyl 列, 由 build_panel.py 生成)
输出:
  output/tables/table_methyl_results.csv  (crude / adjusted / adjusted_obesity)
  output/tables/table_methyl_rcs.csv      (RCS 总体关联 + 非线性联合检验)
  output/tables/table_methyl_robust.csv   (排除甲基暴露不可靠国家后的稳健主结果)
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加载配置
_cfg_path = os.path.join(_BASE, "config.py")
_cfg_spec = importlib.util.spec_from_file_location("_cfg", _cfg_path)
cfg = importlib.util.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(cfg)

# 复用 07 的 RCS 基函数与联合 Wald 检验
_fe07_path = os.path.join(_BASE, "analysis", "fe_regression.py")
_fe07_spec = importlib.util.spec_from_file_location("_fe07", _fe07_path)
fe07 = importlib.util.module_from_spec(_fe07_spec)
_fe07_spec.loader.exec_module(fe07)

COVARIATES = list(cfg.CORE_COVARIATES)   # [log_gdp, urban_pct, pm25_lag10_15]
CONFOUNDER = "overweight_rate"
MAIN_EXP = "log2_methyl"


def fit_fe_generic(sub, exog_cols, main_exp):
    """双向固定效应 + 国家聚类 SE, 返回主暴露 main_exp 的估计。"""
    from linearmodels.panel import PanelOLS
    d = sub.set_index(["iso3", "year"])
    mod = PanelOLS(dependent=d["log_asir"], exog=d[exog_cols],
                   entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    beta = res.params[main_exp]
    se = res.std_errors[main_exp]
    pval = res.pvalues[main_exp]
    ci = res.conf_int().loc[main_exp]
    return beta, se, pval, ci["lower"], ci["upper"]


def main():
    cfg.ensure_dirs()
    panel = pd.read_csv(os.path.join(cfg.PANEL_DIR, "panel_covariates.csv"))
    if MAIN_EXP not in panel.columns:
        raise SystemExit("panel_covariates.csv 缺少 log2_methyl, 请先运行 build_panel.py")

    knot_q = list(cfg.RCS_KNOT_QUANTILES)
    n_spline = len(knot_q) - 2
    spline_cols = [f"rcs_s{i+1}" for i in range(n_spline)]
    has_overweight = CONFOUNDER in panel.columns

    rows, rcs_rows, robust_rows = [], [], []

    for sex in ["female", "male"]:
        sub_all = panel[panel["sex"] == sex].copy()
        sub_cc = sub_all.dropna(subset=COVARIATES + [MAIN_EXP, "log_asir"]).copy()

        # 线性: crude / adjusted
        for label, exog in [("crude", [MAIN_EXP]),
                            ("adjusted", [MAIN_EXP] + COVARIATES)]:
            beta, se, pval, lo, hi = fit_fe_generic(sub_cc, exog, MAIN_EXP)
            rows.append({"sex": sex, "model": label, "n_obs": len(sub_cc),
                         "n_countries": sub_cc["iso3"].nunique(),
                         "beta": beta, "se": se, "ci_lower": lo, "ci_upper": hi,
                         "p_value": pval,
                         "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0})
            print(f"  [{sex}/{label}] n={len(sub_cc)} beta={beta:.4f} "
                  f"p={pval:.4g} exp(b)-1={(np.exp(beta)-1)*100:+.2f}%")

        # adjusted_obesity
        if has_overweight:
            ob_cols = COVARIATES + [CONFOUNDER]
            sub_ob = sub_all.dropna(subset=ob_cols + [MAIN_EXP, "log_asir"]).copy()
            beta, se, pval, lo, hi = fit_fe_generic(sub_ob, [MAIN_EXP] + ob_cols, MAIN_EXP)
            rows.append({"sex": sex, "model": "adjusted_obesity", "n_obs": len(sub_ob),
                         "n_countries": sub_ob["iso3"].nunique(),
                         "beta": beta, "se": se, "ci_lower": lo, "ci_upper": hi,
                         "p_value": pval,
                         "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0})
            print(f"  [{sex}/adjusted_obesity] n={len(sub_ob)} beta={beta:.4f} "
                  f"p={pval:.4g} exp(b)-1={(np.exp(beta)-1)*100:+.2f}%")

        # RCS 非线性检验 (与 adjusted 同设定)
        from linearmodels.panel import PanelOLS
        knots = np.quantile(sub_cc[MAIN_EXP].values, knot_q)
        basis = fe07.rcs_basis(sub_cc[MAIN_EXP].values, knots)
        sub_rcs = sub_cc.copy()
        for i, col in enumerate(spline_cols):
            sub_rcs[col] = basis[:, i]
        exog_rcs = [MAIN_EXP] + spline_cols + COVARIATES
        d = sub_rcs.set_index(["iso3", "year"])
        res = PanelOLS(dependent=d["log_asir"], exog=d[exog_rcs],
                       entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True)
        nl_stat, nl_df, nl_p = fe07._joint_wald(res, spline_cols)
        ov_stat, ov_df, ov_p = fe07._joint_wald(res, [MAIN_EXP] + spline_cols)
        conclusion = "nonlinear" if nl_p < 0.05 else "linear"
        rcs_rows.append({"sex": sex, "n_obs": len(sub_rcs),
                         "n_countries": sub_rcs["iso3"].nunique(),
                         "overall_wald_stat": ov_stat, "overall_df": ov_df,
                         "overall_p_value": ov_p,
                         "nonlinear_wald_stat": nl_stat, "nonlinear_df": nl_df,
                         "nonlinear_p_value": nl_p,
                         "linear_beta": float(res.params[MAIN_EXP]),
                         "conclusion": conclusion})
        print(f"  [{sex}/RCS] knots={np.round(knots,3)} overall p={ov_p:.4g} "
              f"nonlin p={nl_p:.4g} -> {conclusion}")

        # 稳健主结果: 排除甲基暴露接近 0 的国家 (log2 极端杠杆点)
        if "methyl_lag10_15" in panel.columns:
            cm = panel[panel["sex"] == sex].groupby("iso3")["methyl_lag10_15"].mean()
            unreliable = set(cm[cm < 1e-3].index)  # < 1g, 视为清单覆盖不可靠
            sub_ro = sub_cc[~sub_cc["iso3"].isin(unreliable)].copy()
            beta, se, pval, lo, hi = fit_fe_generic(sub_ro, [MAIN_EXP] + COVARIATES, MAIN_EXP)
            robust_rows.append({"sex": sex, "excluded": ",".join(sorted(unreliable)),
                                "n_obs": len(sub_ro), "n_countries": sub_ro["iso3"].nunique(),
                                "beta": beta, "se": se, "ci_lower": lo, "ci_upper": hi,
                                "p_value": pval,
                                "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0})
            print(f"  [{sex}/robust] 排除 {len(unreliable)} 国 n={len(sub_ro)} "
                  f"beta={beta:.4f} p={pval:.4g}")

    pd.DataFrame(rows).to_csv(
        os.path.join(cfg.OUTPUT_DIR, "tables", "table_methyl_results.csv"), index=False)
    pd.DataFrame(rcs_rows).to_csv(
        os.path.join(cfg.OUTPUT_DIR, "tables", "table_methyl_rcs.csv"), index=False)
    if robust_rows:
        pd.DataFrame(robust_rows).to_csv(
            os.path.join(cfg.OUTPUT_DIR, "tables", "table_methyl_robust.csv"), index=False)
    print("Saved: table_methyl_results.csv / table_methyl_rcs.csv / table_methyl_robust.csv")


if __name__ == "__main__":
    main()
