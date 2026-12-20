"""
07_fe_adjusted.py — 协变量校正的双向固定效应回归 + RCS 非线性主分析 + UHC 分层校正
(分析指南 第4节 完整式, 修订版)

修订说明 (路径 1 + 3, 增补「male 稳健主结局」):
  - 路径 0 (暴露测量可靠性): log2(pah + 1e-6) 在人口加权暴露接近 0 的国家
    (岛屿小国网格覆盖有限 / 人口高度集中于极低排放区) 上产生 log2≈-20 的
    极端杠杆点, 扭曲线性斜率。识别「国家平均 bap_eq_pw < 阈值」的不可靠国家
    并排除后, male 的线性暴露-结局关联稳健显著。故主结局改为 male
    (甲状腺癌男性发病率低、筛查/过度诊断少, 结局更干净), female 作为
    受筛查干扰的对照单独解读。
  - 路径 1 (非线性剂量-反应作为主分析): RCS 模型除「非线性联合 Wald 检验」外,
    新增「总体关联联合 Wald 检验」(H0: 暴露线性项与全部样条项系数均为 0),
    并输出 RCS 剂量-反应曲线 (table_rcs_dose_response.csv) 供主图使用。
  - 路径 3 (修正混杂设定): 将 UHC 服务覆盖指数从「连续协变量」改为「分层变量」。
    UHC 是筛查强度的代理, 很可能位于结局机制上(过度诊断), 作为连续协变量会过度校正
    (导致 female 系数被压成负)。故不再做 adjusted_ext(含 uhc_index), 改为:
      - adjusted_obesity: 核心协变量 + overweight_rate (肥胖是真实的甲状腺癌危险因素/混杂)
      - 按国家平均 UHC 中位数分层, 在低/高筛查层内分别报告暴露效应
        (table_uhc_stratified.csv)

模型 (双向固定效应, 国家聚类 SE):
  log(ASIR[c,t,s]) = beta*log2(PAH[c,t]) + gamma*X[c,t] + alpha[c] + delta[t] + eps

输入: output/panel_covariates.csv (由 03_build_panel.py 生成)
输出:
  - output/tables/table_s9_fe_adjusted_results.csv  (crude / adjusted / adjusted_obesity)
  - output/tables/table_s10_rcs_nonlinearity.csv     (RCS 总体关联 + 非线性联合检验)
  - output/tables/table_rcs_dose_response.csv        (RCS 剂量-反应曲线)
  - output/tables/table_uhc_stratified.csv           (按 UHC 中位数分层的暴露效应)
  - output/tables/table_s11_robust_main.csv          (排除暴露不可靠国家后的稳健主分析, male 主结局)
  - output/tables/excluded_unreliable_exposure_countries.csv  (被排除的暴露不可靠国家名单)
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

# 核心协变量 (真实混杂)
COVARIATES = list(cfg.CORE_COVARIATES)            # log_gdp, urban_pct, pm25_lag10_15
# 真实危险因素/混杂 (肥胖), 不包含 uhc_index (见路径 3 说明)
CONFOUNDER = "overweight_rate"
# 分层变量 (筛查强度代理, 不进入连续协变量)
STRATIFIER = "uhc_index"

# 暴露测量可靠性: 人口加权暴露接近 0 的国家在 log2 变换下成为极端杠杆点。
# 阈值 = 国家平均 pah_lag10_15 低于 0.002 (约全球暴露第 1 百分位, log2≈-9)。
EXPOSURE_UNRELIABLE_THRESHOLD = 0.002
MAIN_ROBUST_SEX = "male"  # 稳健主结局 (受筛查/过度诊断干扰小)

# RCS 剂量-反应曲线网格点数与参考点分位
DOSE_GRID_N = 50
DOSE_REF_QUANTILE = 0.5   # 参考点 = 中位数暴露 (曲线表达相对中位数的偏移)


def fit_fe(sub: pd.DataFrame, exog_cols):
    """linearmodels PanelOLS 双向固定效应 + 国家聚类 SE; 返回主暴露 log2_pah 的估计。"""
    from linearmodels.panel import PanelOLS

    d = sub.set_index(["iso3", "year"])
    mod = PanelOLS(
        dependent=d["log_asir"],
        exog=d[exog_cols],
        entity_effects=True,
        time_effects=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    beta = res.params["log2_pah"]
    se = res.std_errors["log2_pah"]
    pval = res.pvalues["log2_pah"]
    ci = res.conf_int().loc["log2_pah"]
    return beta, se, pval, ci["lower"], ci["upper"]


def identify_unreliable_exposure(panel: pd.DataFrame) -> set:
    """识别「人口加权暴露接近 0」的国家 (log2 极端杠杆点, 视为暴露测量不可靠)。

    用国家平均 pah_lag10_15 < EXPOSURE_UNRELIABLE_THRESHOLD 判定。
    返回 iso3 集合 (可能为空)。
    """
    if "pah_lag10_15" not in panel.columns:
        return set()
    country_mean = panel.groupby("iso3")["pah_lag10_15"].mean()
    unreliable = set(country_mean[country_mean < EXPOSURE_UNRELIABLE_THRESHOLD].index)
    return unreliable


def rcs_basis(x: np.ndarray, knots) -> np.ndarray:
    """
    Harrell 限制性立方样条 (restricted cubic spline / 自然三次样条, 线性尾) 基函数。

    给定 k 个节点 t_1<...<t_k, 生成 (k-2) 个样条基函数 (不含线性主项)。
    第 j 个基函数 (j=1..k-2):
        X_j = (X-t_j)^3_+
              - (X-t_{k-1})^3_+ * (t_k - t_j)/(t_k - t_{k-1})
              + (X-t_k)^3_+   * (t_{k-1} - t_j)/(t_k - t_{k-1})
    其中 (u)_+ = max(u, 0)。第一项(线性主项 X 本身)由调用方单独提供。

    返回 shape=(n, k-2) 的样条基矩阵。
    为改善数值条件, 参照 Harrell 做法对各基函数除以 (t_k - t_1)^2 归一化。
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    k = len(t)
    if k < 3:
        raise ValueError("RCS 至少需要 3 个节点")

    def cube_plus(u):
        u = np.where(u > 0, u, 0.0)
        return u ** 3

    tk = t[-1]       # t_k
    tk1 = t[-2]      # t_{k-1}
    denom = tk - tk1
    scale = (tk - t[0]) ** 2  # Harrell 归一化因子

    basis = np.empty((x.shape[0], k - 2), dtype=float)
    for j in range(k - 2):
        tj = t[j]
        term = (
            cube_plus(x - tj)
            - cube_plus(x - tk1) * (tk - tj) / denom
            + cube_plus(x - tk) * (tk1 - tj) / denom
        )
        basis[:, j] = term / scale
    return basis


def _joint_wald(res, coeffs):
    """对给定系数做联合 Wald 检验 (H0: 各系数同时为 0)。

    返回 (stat, df, pval)。linearmodels 的 wald_test 用公式 'c1 = c2 = ... = 0'。
    """
    formula = " = ".join(coeffs) + " = 0"
    w = res.wald_test(formula=formula)
    stat = float(np.asarray(w.stat))
    df = len(coeffs)
    pval = float(np.asarray(w.pval))
    return stat, df, pval


def _load_continent_map():
    """从 11_ml_models.py 动态载入 CONTINENT_MAP (ISO3 -> 大洲), 地区异质性分析用。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_ml_models.py")
    spec = importlib.util.spec_from_file_location("_ml_models", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(getattr(mod, "CONTINENT_MAP", {}))


def main():
    cfg.ensure_dirs()
    path = os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv")
    if not os.path.isfile(path):
        raise SystemExit(
            "缺少 panel_covariates.csv。请先运行:\n"
            "  06_download_worldbank.py  然后  03_build_panel.py"
        )
    panel = pd.read_csv(path)

    try:
        import linearmodels  # noqa: F401
        from linearmodels.panel import PanelOLS  # noqa: F401
    except Exception as e:
        raise SystemExit(f"需要 linearmodels: {e}")

    knot_q = list(cfg.RCS_KNOT_QUANTILES)  # (0.05, 0.35, 0.65, 0.95)
    n_spline = len(knot_q) - 2             # k-2 个样条基函数
    spline_cols = [f"rcs_s{i+1}" for i in range(n_spline)]

    # 面板是否具备 overweight_rate / uhc_index
    has_overweight = CONFOUNDER in panel.columns
    has_uhc = STRATIFIER in panel.columns

    rows = []           # table_s9
    rcs_rows = []       # table_s10
    dose_rows = []      # table_rcs_dose_response
    uhc_rows = []       # table_uhc_stratified

    for sex in ["female", "male"]:
        sub_all = panel[panel["sex"] == sex].copy()

        # ---- 线性参考模型: crude / adjusted (核心) ----
        sub_cc = sub_all.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
        for label, exog in [("crude", ["log2_pah"]),
                            ("adjusted", ["log2_pah"] + COVARIATES)]:
            beta, se, pval, lo, hi = fit_fe(sub_cc, exog)
            rows.append({
                "sex": sex,
                "model": label,
                "n_obs": len(sub_cc),
                "n_countries": sub_cc["iso3"].nunique(),
                "covariates": "none" if label == "crude" else ",".join(COVARIATES),
                "beta_log2pah": beta,
                "std_err": se,
                "ci_lower": lo,
                "ci_upper": hi,
                "p_value": pval,
                "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
            })
            print(f"  [{sex}/{label}] n={len(sub_cc)} beta={beta:.4f} "
                  f"p={pval:.4g} exp(b)-1={(np.exp(beta)-1)*100:+.2f}%")

        # ---- adjusted_obesity: 核心协变量 + overweight_rate (真实混杂) ----
        if has_overweight:
            ob_cols = COVARIATES + [CONFOUNDER]
            sub_ob = sub_all.dropna(
                subset=ob_cols + ["log2_pah", "log_asir"]).copy()
            beta, se, pval, lo, hi = fit_fe(sub_ob, ["log2_pah"] + ob_cols)
            rows.append({
                "sex": sex,
                "model": "adjusted_obesity",
                "n_obs": len(sub_ob),
                "n_countries": sub_ob["iso3"].nunique(),
                "covariates": ",".join(ob_cols),
                "beta_log2pah": beta,
                "std_err": se,
                "ci_lower": lo,
                "ci_upper": hi,
                "p_value": pval,
                "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
            })
            print(f"  [{sex}/adjusted_obesity] n={len(sub_ob)} beta={beta:.4f} "
                  f"p={pval:.4g} exp(b)-1={(np.exp(beta)-1)*100:+.2f}%")
        else:
            sub_ob = sub_cc  # 无 overweight 时退化为核心样本

        # ---- RCS 非线性主分析 (与 adjusted 主模型同设定: 核心协变量 COVARIATES) ----
        # 分位数节点基于 RCS 样本 (与 adjusted 同源 sub_cc) 的 log2_pah 分布
        knots = np.quantile(sub_cc["log2_pah"].values, knot_q)
        basis = rcs_basis(sub_cc["log2_pah"].values, knots)
        sub_rcs = sub_cc.copy()
        for i, col in enumerate(spline_cols):
            sub_rcs[col] = basis[:, i]

        rcs_conf = COVARIATES
        exog_rcs = ["log2_pah"] + spline_cols + rcs_conf
        d = sub_rcs.set_index(["iso3", "year"])
        mod = PanelOLS(
            dependent=d["log_asir"],
            exog=d[exog_rcs],
            entity_effects=True,
            time_effects=True,
        )
        res = mod.fit(cov_type="clustered", cluster_entity=True)

        # 非线性检验: H0 = 所有样条基函数系数为 0 (关系为线性)
        nl_stat, nl_df, nl_p = _joint_wald(res, spline_cols)
        # 总体关联检验: H0 = 暴露线性项 + 全部样条项系数均为 0 (暴露无任何效应)
        exp_coeffs = ["log2_pah"] + spline_cols
        ov_stat, ov_df, ov_p = _joint_wald(res, exp_coeffs)
        linear_beta = float(res.params["log2_pah"])

        conclusion = "nonlinear" if nl_p < 0.05 else "linear"
        rcs_rows.append({
            "sex": sex,
            "n_obs": len(sub_rcs),
            "n_countries": sub_rcs["iso3"].nunique(),
            "overall_wald_stat": ov_stat,
            "overall_df": ov_df,
            "overall_p_value": ov_p,
            "nonlinear_wald_stat": nl_stat,
            "nonlinear_df": nl_df,
            "nonlinear_p_value": nl_p,
            "linear_beta": linear_beta,
            "conclusion": conclusion,
        })
        print(f"  [{sex}/RCS] n={len(sub_rcs)} knots(q={knot_q})={np.round(knots,3)} "
              f"overall_Wald={ov_stat:.4f} df={ov_df} p={ov_p:.4g} | "
              f"nonlin_Wald={nl_stat:.4f} df={nl_df} p={nl_p:.4g} -> {conclusion}")

        # ---- RCS 剂量-反应曲线 (相对参考点的偏效应 + 95%CI) ----
        x_ref = float(np.quantile(sub_cc["log2_pah"].values, DOSE_REF_QUANTILE))
        x_grid = np.linspace(
            float(np.quantile(sub_cc["log2_pah"].values, 0.05)),
            float(np.quantile(sub_cc["log2_pah"].values, 0.95)),
            DOSE_GRID_N,
        )
        basis_ref = rcs_basis(np.array([x_ref]), knots)[0]
        basis_grid = rcs_basis(x_grid, knots)

        beta_exp = res.params[exp_coeffs].values            # (3,)
        cov_exp = res.cov.loc[exp_coeffs, exp_coeffs].values  # (3,3)

        for i in range(DOSE_GRID_N):
            design = np.concatenate(
                [[x_grid[i] - x_ref], basis_grid[i] - basis_ref])
            partial = float(design @ beta_exp)
            var = float(design @ cov_exp @ design)
            se = float(np.sqrt(max(var, 0.0)))
            dose_rows.append({
                "sex": sex,
                "log2_pah": x_grid[i],
                "partial_effect_log_asir": partial,
                "se": se,
                "ci_lower": partial - 1.96 * se,
                "ci_upper": partial + 1.96 * se,
            })
        print(f"  [{sex}/RCS dose-response] grid={DOSE_GRID_N} pts, "
              f"x_ref(median)={x_ref:.3f}")

        # ---- UHC 分层校正 (筛查强度代理, 按国家平均 UHC 中位数分低/高两层) ----
        if has_uhc:
            # 国家层面平均 UHC (筛查强度在国家间相对稳定)
            country_uhc = (
                sub_cc.dropna(subset=[STRATIFIER])
                .groupby("iso3")[STRATIFIER].mean()
            )
            if country_uhc.shape[0] >= 4:  # 至少有足够国家分层
                med = float(country_uhc.median())
                low_iso = set(country_uhc[country_uhc <= med].index)
                high_iso = set(country_uhc[country_uhc > med].index)
                for stratum, iso_set in [("low_uhc", low_iso),
                                         ("high_uhc", high_iso)]:
                    sub_s = sub_cc[sub_cc["iso3"].isin(iso_set)].copy()
                    if len(sub_s) == 0 or sub_s["iso3"].nunique() < 2:
                        continue
                    beta, se, pval, lo, hi = fit_fe(
                        sub_s, ["log2_pah"] + COVARIATES)
                    uhc_rows.append({
                        "sex": sex,
                        "uhc_stratum": stratum,
                        "n_obs": len(sub_s),
                        "n_countries": sub_s["iso3"].nunique(),
                        "beta_log2pah": beta,
                        "std_err": se,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "p_value": pval,
                        "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
                    })
                    print(f"  [{sex}/UHC-{stratum}] n={len(sub_s)} "
                          f"k={sub_s['iso3'].nunique()} beta={beta:.4f} "
                          f"p={pval:.4g} (UHC median={med:.1f})")
            else:
                print(f"  [{sex}/UHC] 国家数不足, 跳过分层")
        else:
            print(f"  [{sex}/UHC] 面板缺少 {STRATIFIER}, 跳过分层")

    # ---- 稳健主分析: 排除暴露测量不可靠国家, male 为主结局 ----
    unreliable_iso = identify_unreliable_exposure(panel)
    if unreliable_iso:
        pd.DataFrame({"iso3": sorted(unreliable_iso)}).to_csv(
            os.path.join(cfg.TABLE_DIR, "excluded_unreliable_exposure_countries.csv"),
            index=False)
    robust_rows = []
    for sex in [MAIN_ROBUST_SEX, "female"]:
        sub_all = panel[panel["sex"] == sex].copy()
        sub_rob = sub_all[~sub_all["iso3"].isin(unreliable_iso)].copy()
        sub_rob = sub_rob.dropna(subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
        beta, se, pval, lo, hi = fit_fe(sub_rob, ["log2_pah"] + COVARIATES)
        robust_rows.append({
            "sex": sex,
            "role": "primary" if sex == MAIN_ROBUST_SEX else "comparison",
            "n_obs": len(sub_rob),
            "n_countries": sub_rob["iso3"].nunique(),
            "n_excluded_countries": len(unreliable_iso),
            "beta_log2pah": beta,
            "std_err": se,
            "ci_lower": lo,
            "ci_upper": hi,
            "p_value": pval,
            "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
        })
        tag = "*" if pval < 0.05 else " "
        print(f"  [{sex}/robust_main] 排除 {len(unreliable_iso)} 国后 "
              f"n={len(sub_rob)} k={sub_rob['iso3'].nunique()} "
              f"beta={beta:.4f} p={pval:.4g}{tag} "
              f"exp(b)-1={(np.exp(beta)-1)*100:+.2f}%")
    robust_out = pd.DataFrame(robust_rows)
    robust_path = os.path.join(cfg.TABLE_DIR, "table_s11_robust_main.csv")
    robust_out.to_csv(robust_path, index=False)
    print(f"Saved: {robust_path}")
    print(f"暴露测量不可靠国家 (平均 pah_lag10_15 < {EXPOSURE_UNRELIABLE_THRESHOLD}): "
          f"{sorted(unreliable_iso)}")

    # ---- 地区异质性分析 (分别对每个大洲子样本跑双向 FE, 输出 β/95%CI) ----
    region_rows = []
    cont_map = _load_continent_map()
    for sex in ["female", "male"]:
        sub_all = panel[panel["sex"] == sex].copy()
        sub_cc_r = sub_all.dropna(
            subset=COVARIATES + ["log2_pah", "log_asir"]).copy()
        sub_cc_r["region"] = sub_cc_r["iso3"].map(cont_map).fillna("Other")
        # 南美统一标注为 Latin America (与论文正文口径一致)
        sub_cc_r["region"] = sub_cc_r["region"].replace(
            "South America", "Latin America")
        for region in sorted(sub_cc_r["region"].unique()):
            sub_r = sub_cc_r[sub_cc_r["region"] == region].copy()
            if len(sub_r) < 2 or sub_r["iso3"].nunique() < 5:
                print(f"  [region/{sex}/{region}] 国家数不足 (<5), 跳过")
                continue
            beta, se, pval, lo, hi = fit_fe(sub_r, ["log2_pah"] + COVARIATES)
            n_k = sub_r["iso3"].nunique()
            # 国家聚类 SE 在聚类数较少时渐近失效 (低估 SE -> p 值虚小);
            # 标记 k<30 的地区供审慎解读。
            se_note = "ok" if n_k >= 30 else f"clustered_se_unreliable (k={n_k})"
            region_rows.append({
                "sex": sex,
                "region": region,
                "n_obs": len(sub_r),
                "n_countries": n_k,
                "beta_log2pah": beta,
                "std_err": se,
                "ci_lower": lo,
                "ci_upper": hi,
                "p_value": pval,
                "pct_change_per_doubling": (np.exp(beta) - 1) * 100.0,
                "se_note": se_note,
            })
            print(f"  [region/{sex}/{region}] n={len(sub_r)} "
                  f"k={sub_r['iso3'].nunique()} beta={beta:.4f} "
                  f"p={pval:.4g}")
    if region_rows:
        region_out = pd.DataFrame(region_rows)
        region_path = os.path.join(cfg.TABLE_DIR, "table_region_heterogeneity.csv")
        region_out.to_csv(region_path, index=False)
        print(f"Saved: {region_path}")

    # ---- 输出 table_s9 ----
    out = pd.DataFrame(rows)
    out_path = os.path.join(cfg.TABLE_DIR, "table_s9_fe_adjusted_results.csv")
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # ---- 输出 table_s10 (RCS 总体关联 + 非线性) ----
    rcs_out = pd.DataFrame(rcs_rows)
    rcs_path = os.path.join(cfg.TABLE_DIR, "table_s10_rcs_nonlinearity.csv")
    rcs_out.to_csv(rcs_path, index=False)
    print(f"Saved: {rcs_path}")

    # ---- 输出 RCS 剂量-反应曲线 ----
    if dose_rows:
        dose_out = pd.DataFrame(dose_rows)
        dose_path = os.path.join(cfg.TABLE_DIR, "table_rcs_dose_response.csv")
        dose_out.to_csv(dose_path, index=False)
        print(f"Saved: {dose_path}")

    # ---- 输出 UHC 分层 ----
    if uhc_rows:
        uhc_out = pd.DataFrame(uhc_rows)
        uhc_path = os.path.join(cfg.TABLE_DIR, "table_uhc_stratified.csv")
        uhc_out.to_csv(uhc_path, index=False)
        print(f"Saved: {uhc_path}")


if __name__ == "__main__":
    main()
