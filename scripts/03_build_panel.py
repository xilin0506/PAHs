"""
03_build_panel.py — 暴露变换 + 滞后窗口 + 合并主分析面板

Step 3-4 (分析指南):
  - 主暴露 = 人口加权毒性当量 bap_eq_pw (PW_BaP_eq); 单一 BaP bap_only_pw 保留供 SEN-04
  - 暴露滞后: lag10_15[c,t] = mean(pah[c, t-15 .. t-10])
  - 变换: log2_pah = log2(pah_lag10_15 + 1e-6); log2_bap_only = log2(bap_only_lag10_15 + 1e-6)
          log_asir = log(asir + 1e-6)
  - 合并键 (iso3, year), sex 展开为行
  - 完整性检查: asir / log2_pah 缺失 -> 删行 (不插补; 协变量不在此删)

输出: output/panel_main.csv        (核心列 + log2_bap_only)
      output/panel_covariates.csv  (核心列 + log2_bap_only + 协变量)
      output/coverage_matrix.csv   (iso3, year, has_pah, has_asir, has_covariates)
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)


def build_lagged_exposure(exp_df: pd.DataFrame,
                          value_col: str = "bap_eq_pw",
                          out_col: str = "pah_lag10_15") -> pd.DataFrame:
    """基于指定暴露列 (value_col) 生成 lag10_15 暴露 (主分析期各年)。

    主暴露改用人口加权毒性当量 bap_eq_pw (SubTask 5.1);
    单一 BaP 人口加权 bap_only_pw 走同一逻辑供 SEN-04 (SubTask 5.2)。
    滞后窗口逻辑不变: 取 t-15..t-10 的均值。
    """
    lag_lo, lag_hi = cfg.LAG  # (10, 15)
    exp_df = exp_df.sort_values(["iso3", "year"])
    # 宽表: index=iso3, columns=year, values=value_col
    wide = exp_df.pivot(index="iso3", columns="year", values=value_col)

    records = []
    for iso3, row in wide.iterrows():
        for t in cfg.ANALYSIS_YEARS:
            years_window = [t - k for k in range(lag_lo, lag_hi + 1)]  # t-10..t-15
            vals = [row.get(y, np.nan) for y in years_window]
            vals = [v for v in vals if pd.notna(v)]
            if not vals:
                continue
            records.append({
                "iso3": iso3,
                "year": t,
                out_col: float(np.mean(vals)),
            })
    return pd.DataFrame(records)


def build_lagged_covariate(wb_df: pd.DataFrame, col: str) -> pd.DataFrame:
    """对某协变量按与 PAHs 相同的 lag10_15 窗口取均值。输出列名 {col}_lag10_15。"""
    lag_lo, lag_hi = cfg.LAG
    wide = wb_df.pivot(index="iso3", columns="year", values=col)
    records = []
    for iso3, row in wide.iterrows():
        for t in cfg.ANALYSIS_YEARS:
            years_window = [t - k for k in range(lag_lo, lag_hi + 1)]
            vals = [row.get(y, np.nan) for y in years_window]
            vals = [v for v in vals if pd.notna(v)]
            if not vals:
                continue
            records.append({"iso3": iso3, "year": t, f"{col}_lag10_15": float(np.mean(vals))})
    return pd.DataFrame(records)


def main():
    cfg.ensure_dirs()

    # 暴露源: GEMS 40 种 PAH 按 TEF 加权的国家级总排放 BaP_eq (替代 PKU 4 种人口加权暴露)
    # 口径: 总排放(Mg) -> lag10_15 -> log2 变换; 国家 FE 吸收国家规模, 无需人口标准化。
    gems_path = os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_gems.csv")
    exp_df = pd.read_csv(gems_path).rename(columns={"bap_eq_gems": "bap_eq_pw"})
    # 单一 BaP 对照: GEMS 中 Benzo(a)pyrene 单化合物排放 (供 SEN-04)
    comp = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_gems_compound.csv"))
    bap_only = (comp[comp["compound"] == "Benzo(a)pyrene"][["iso3", "year", "emission"]]
                .rename(columns={"emission": "bap_only_pw"}))
    exp_df = exp_df.merge(bap_only, on=["iso3", "year"], how="left")
    # 甲基 PAH TEF 加权暴露 (10 种按母体 TEF 加权): 并列第二暴露
    methyl_df = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_methyl.csv"))
    exp_df = exp_df.merge(methyl_df, on=["iso3", "year"], how="left")
    # 40 种全 PAH 加权 BaP_eq (非甲基 TEF + 甲基母体 TEF): 第三套集合暴露
    all40_df = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_all40.csv"))
    exp_df = exp_df.merge(all40_df, on=["iso3", "year"], how="left")

    asir_df = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "asir_country.csv"))

    lag_df = build_lagged_exposure(exp_df, value_col="bap_eq_pw",
                                   out_col="pah_lag10_15")
    lag_df["log2_pah"] = np.log2(lag_df["pah_lag10_15"] + 1e-6)

    # 单一 BaP 人口加权暴露 (SubTask 5.2): 供 SEN-04 替代暴露对照
    bap_only_df = build_lagged_exposure(exp_df, value_col="bap_only_pw",
                                        out_col="bap_only_lag10_15")
    bap_only_df["log2_bap_only"] = np.log2(bap_only_df["bap_only_lag10_15"] + 1e-6)

    # 甲基 PAH TEF 加权暴露 (并列第二暴露): 加权总量 -> lag10_15 -> log2
    methyl_lag_df = build_lagged_exposure(exp_df, value_col="bap_eq_methyl",
                                          out_col="methyl_lag10_15")
    methyl_lag_df["log2_methyl"] = np.log2(methyl_lag_df["methyl_lag10_15"] + 1e-6)

    # 40 种全 PAH 加权 BaP_eq (第三套集合暴露): 加权总量 -> lag10_15 -> log2
    all40_lag_df = build_lagged_exposure(exp_df, value_col="bap_eq_all40",
                                         out_col="all40_lag10_15")
    all40_lag_df["log2_all40"] = np.log2(all40_lag_df["all40_lag10_15"] + 1e-6)

    # 合并: 以 ASIR (含 sex) 为左, 与主暴露 / 单一 BaP / 甲基暴露 / 全40暴露内连接键 (iso3, year)
    panel = asir_df.merge(lag_df, on=["iso3", "year"], how="left")
    panel = panel.merge(bap_only_df, on=["iso3", "year"], how="left")
    panel = panel.merge(methyl_lag_df, on=["iso3", "year"], how="left")
    panel = panel.merge(all40_lag_df, on=["iso3", "year"], how="left")
    panel["log_asir"] = np.log(panel["asir"] + 1e-6)

    # ---- 合并 World Bank 协变量 (若已下载) ----
    wb_path = os.path.join(cfg.OUTPUT_DIR, "worldbank_covariates.csv")
    cov_cols = []       # 核心协变量: 高覆盖率, 用于 07 校正模型完整病例过滤
    extra_cols = []     # 扩展协变量: 稀疏或可选, 合入面板供敏感性分析, 不参与完整病例过滤
    if os.path.isfile(wb_path):
        wb = pd.read_csv(wb_path)
        # 当期协变量: log_gdp, urban_pct (随国家发展缓变, 用结局当年)
        cur = wb[["iso3", "year", "log_gdp", "urban_pct"]].copy()
        panel = panel.merge(cur, on=["iso3", "year"], how="left")
        # 滞后协变量: pm25 与 PAHs 同滞后窗口 (分析指南 Step1)
        pm_lag = build_lagged_covariate(wb, "pm25")  # -> pm25_lag10_15
        panel = panel.merge(pm_lag, on=["iso3", "year"], how="left")
        cov_cols = ["log_gdp", "urban_pct", "pm25_lag10_15"]
        print(f"合并 World Bank 核心协变量: {cov_cols}")
        # 扩展协变量 (超重率高覆盖 / 吸烟率稀疏), 当期值
        for wb_col, out_col in [("overweight_rate", "overweight_rate"),
                                ("smoking_rate", "smoking_rate")]:
            if wb_col in wb.columns:
                panel = panel.merge(wb[["iso3", "year", wb_col]], on=["iso3", "year"], how="left")
                extra_cols.append(out_col)
    else:
        print("[info] 未找到 worldbank_covariates.csv, 跳过协变量合并 "
              "(先运行 06_download_worldbank.py)")

    # ---- 合并 WHO UHC 服务覆盖指数 (若已下载) ----
    uhc_path = os.path.join(cfg.OUTPUT_DIR, "who_uhc.csv")
    if os.path.isfile(uhc_path):
        uhc = pd.read_csv(uhc_path)[["iso3", "year", "uhc_index"]]
        panel = panel.merge(uhc, on=["iso3", "year"], how="left")
        extra_cols.append("uhc_index")
        print(f"合并 WHO UHC: uhc_index")
    if extra_cols:
        print(f"扩展协变量 (供敏感性分析, 不参与完整病例过滤): {extra_cols}")

    # ---- coverage matrix (合并前的可用性, 基于 iso3, year) ----
    keys = pd.MultiIndex.from_product(
        [sorted(set(exp_df["iso3"]) | set(asir_df["iso3"])), cfg.ANALYSIS_YEARS],
        names=["iso3", "year"],
    ).to_frame(index=False)
    has_pah = lag_df[["iso3", "year"]].drop_duplicates().assign(has_pah=1)
    has_asir = asir_df[["iso3", "year"]].drop_duplicates().assign(has_asir=1)
    cov = keys.merge(has_pah, on=["iso3", "year"], how="left") \
              .merge(has_asir, on=["iso3", "year"], how="left")
    cov[["has_pah", "has_asir"]] = cov[["has_pah", "has_asir"]].fillna(0).astype(int)
    # has_covariates: 三项协变量全非缺失才算 1
    if cov_cols:
        cov_ok = panel.dropna(subset=cov_cols)[["iso3", "year"]] \
                      .drop_duplicates().assign(has_covariates=1)
        cov = cov.merge(cov_ok, on=["iso3", "year"], how="left")
        cov["has_covariates"] = cov["has_covariates"].fillna(0).astype(int)
    else:
        cov["has_covariates"] = 0
    cov.to_csv(os.path.join(cfg.OUTPUT_DIR, "coverage_matrix.csv"), index=False)

    # ---- 完整性检查: asir / log2_pah 缺失 -> 删行 (协变量不在此删, 交由模型脚本处理) ----
    n0 = len(panel)
    panel = panel.dropna(subset=["asir", "log2_pah"])
    n1 = len(panel)
    print(f"完整性过滤: {n0} -> {n1} 行 (删除 {n0 - n1} 缺失行)")

    keep_cols = (["iso3", "year", "sex", "asir", "log_asir",
                  "pah_lag10_15", "log2_pah",
                  "bap_only_lag10_15", "log2_bap_only",
                  "methyl_lag10_15", "log2_methyl",
                  "all40_lag10_15", "log2_all40"]
                 + cov_cols + extra_cols)
    panel = panel[keep_cols]
    panel = panel.sort_values(["iso3", "year", "sex"]).reset_index(drop=True)

    # 主面板 (向后兼容核心列 + log2_bap_only 供 SEN-04 + log2_methyl 供甲基暴露 + log2_all40 供全40集合暴露)
    out_path = os.path.join(cfg.OUTPUT_DIR, "panel_main.csv")
    panel[["iso3", "year", "sex", "asir", "log_asir",
           "pah_lag10_15", "log2_pah", "log2_bap_only",
           "log2_methyl", "log2_all40"]].to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    # 含协变量面板 (供校正模型 07 使用)
    if cov_cols:
        cov_path = os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv")
        panel.to_csv(cov_path, index=False)
        cc = panel.dropna(subset=cov_cols)
        print(f"Saved: {cov_path}  (核心协变量完整病例 {len(cc)}/{len(panel)} 行, "
              f"{cc['iso3'].nunique()} 国)")
        for c in cov_cols + extra_cols:
            tag = "核心" if c in cov_cols else "扩展"
            print(f"    [{tag}] {c:16s} 覆盖率 {panel[c].notna().mean()*100:5.1f}%")

    print(f"  行数={len(panel)}  国家={panel['iso3'].nunique()}  "
          f"年份={panel['year'].min()}-{panel['year'].max()}")
    print(f"  sex 分布: {panel['sex'].value_counts().to_dict()}")
    assert panel[["iso3", "year", "sex"]].notna().all().all(), "存在缺失键!"
    print("  无缺失键 [OK]")


if __name__ == "__main__":
    main()
