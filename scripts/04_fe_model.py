"""
04_fe_model.py — 双向固定效应面板回归 (分析指南 第4节)

模型: log(ASIR[c,t,s]) = beta * log2(PAH[c,t]) + alpha[c] + delta[t] + eps
  - 国家固定效应 + 年份固定效应
  - 标准误按国家聚类 (cluster_entity=True)
  - 分别对 female / male 运行
  - 输出 exp(beta)-1 = PAHs 翻倍对应 ASIR 百分比变化

优先 linearmodels.PanelOLS; 不可用则回退 statsmodels LSDV。
输出: output/tables/table_s8_fe_main_results.csv
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

np.random.seed(cfg.SEED)  # R-01


def fit_panelols(sub: pd.DataFrame):
    """linearmodels PanelOLS 双向固定效应 + 国家聚类 SE。"""
    from linearmodels.panel import PanelOLS

    d = sub.set_index(["iso3", "year"])
    mod = PanelOLS(
        dependent=d["log_asir"],
        exog=d[["log2_pah"]],
        entity_effects=True,
        time_effects=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    beta = res.params["log2_pah"]
    se = res.std_errors["log2_pah"]
    pval = res.pvalues["log2_pah"]
    ci = res.conf_int().loc["log2_pah"]
    return beta, se, pval, ci["lower"], ci["upper"], "PanelOLS"


def fit_lsdv(sub: pd.DataFrame):
    """回退: statsmodels OLS + C(iso3)+C(year) 哑变量, 国家聚类 SE。"""
    import statsmodels.formula.api as smf

    res = smf.ols("log_asir ~ log2_pah + C(iso3) + C(year)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["iso3"]}
    )
    beta = res.params["log2_pah"]
    se = res.bse["log2_pah"]
    pval = res.pvalues["log2_pah"]
    ci = res.conf_int().loc["log2_pah"]
    return beta, se, pval, ci[0], ci[1], "LSDV"


def main():
    cfg.ensure_dirs()
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_main.csv"))

    try:
        import linearmodels  # noqa: F401
        fitter = fit_panelols
        engine = "linearmodels.PanelOLS"
    except Exception as e:
        print(f"[warn] linearmodels 不可用 ({e}); 回退 LSDV")
        fitter = fit_lsdv
        engine = "statsmodels.LSDV"
    print(f"引擎: {engine}")

    rows = []
    for sex in ["female", "male"]:
        sub = panel[panel["sex"] == sex].copy()
        beta, se, pval, lo, hi, method = fitter(sub)
        rows.append({
            "sex": sex,
            "n_obs": len(sub),
            "n_countries": sub["iso3"].nunique(),
            "beta_log2pah": beta,
            "std_err": se,
            "ci_lower": lo,
            "ci_upper": hi,
            "p_value": pval,
            "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
            "method": method,
        })
        print(f"  [{sex}] n={len(sub)}  beta={beta:.4f}  p={pval:.4g}  "
              f"exp(b)-1={(np.exp(beta)-1)*100:.2f}%")

    out = pd.DataFrame(rows)
    out_path = os.path.join(cfg.TABLE_DIR, "table_s8_fe_main_results.csv")
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
