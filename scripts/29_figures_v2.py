"""
29_figures_v2.py — 重画核心图 (体现时间轴 + 甲基/非甲基两套数据对比)

生成:
  Figure_trend_nonmethyl_vs_methyl.png   全球年度排放总量 1980-2021 (非甲基 BaP_eq vs 甲基求和)
  Figure_dose_response_nonmethyl_vs_methyl.png  甲基 vs 非甲基 的 RCS 剂量-反应对比 (分性别)

说明: 旧 05_figures.py 基于旧的 4 化合物 BaP 数据, 与 GEMS 40 种 (非甲基30 + 甲基10) 脱节。
本脚本直接读 GEMS 国家面板 (country_exposure_*.csv) 与 panel_covariates.csv 重画。
"""
import os
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体 (Windows): 避免中文标签显示为方框
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

_BASE = os.path.dirname(os.path.abspath(__file__))

_cfg_path = os.path.join(_BASE, "00_config.py")
_cfg_spec = importlib.util.spec_from_file_location("_cfg", _cfg_path)
cfg = importlib.util.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(cfg)

_fe07_path = os.path.join(_BASE, "07_fe_adjusted.py")
_fe07_spec = importlib.util.spec_from_file_location("_fe07", _fe07_path)
fe07 = importlib.util.module_from_spec(_fe07_spec)
_fe07_spec.loader.exec_module(fe07)

np.random.seed(cfg.SEED)
DPI = 150
COVARIATES = list(cfg.CORE_COVARIATES)
KNOT_Q = list(cfg.RCS_KNOT_QUANTILES)
DOSE_GRID_N = 50
DOSE_REF_Q = 0.5


def rcs_dose(panel, sex, exp_col):
    """计算某暴露的 RCS 剂量-反应 (相对中位暴露的偏效应 + 95%CI)。"""
    from linearmodels.panel import PanelOLS
    sub = panel[(panel["sex"] == sex)].dropna(
        subset=COVARIATES + [exp_col, "log_asir"]).copy()
    n_spline = len(KNOT_Q) - 2
    spline_cols = [f"rcs_s{i+1}" for i in range(n_spline)]
    knots = np.quantile(sub[exp_col].values, KNOT_Q)
    basis = fe07.rcs_basis(sub[exp_col].values, knots)
    for i, col in enumerate(spline_cols):
        sub[col] = basis[:, i]
    exog = [exp_col] + spline_cols + COVARIATES
    d = sub.set_index(["iso3", "year"])
    res = PanelOLS(dependent=d["log_asir"], exog=d[exog],
                   entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True)

    x_ref = float(np.quantile(sub[exp_col].values, DOSE_REF_Q))
    x_grid = np.linspace(float(np.quantile(sub[exp_col].values, 0.05)),
                         float(np.quantile(sub[exp_col].values, 0.95)),
                         DOSE_GRID_N)
    basis_ref = fe07.rcs_basis(np.array([x_ref]), knots)[0]
    basis_grid = fe07.rcs_basis(x_grid, knots)
    coeffs = [exp_col] + spline_cols
    beta = res.params[coeffs].values
    cov = res.cov.loc[coeffs, coeffs].values

    rows = []
    for i in range(DOSE_GRID_N):
        design = np.concatenate([[x_grid[i] - x_ref], basis_grid[i] - basis_ref])
        partial = float(design @ beta)
        var = float(design @ cov @ design)
        se = float(np.sqrt(max(var, 0.0)))
        rows.append({"x": x_grid[i], "y": partial,
                     "lo": partial - 1.96 * se, "hi": partial + 1.96 * se})
    return pd.DataFrame(rows), x_ref


def fig_trend():
    """全球年度排放总量 1980-2021: 非甲基 BaP_eq vs 甲基求和 (各自独立 y 轴)。"""
    nonm = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_gems.csv"))
    meth = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_methyl.csv"))
    all40 = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_all40.csv"))

    g_nonm = nonm.groupby("year")["bap_eq_gems"].sum()
    g_meth = meth.groupby("year")["bap_eq_methyl"].sum()
    g_all40 = all40.groupby("year")["bap_eq_all40"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=DPI)

    axes[0].plot(g_nonm.index, g_nonm.values, color="#d62728", lw=2.4,
                 label="非甲基 30 种 BaP_eq (TEF 加权)")
    axes[0].plot(g_all40.index, g_all40.values, color="#7f7f7f", lw=1.6, ls="--",
                 label="40 种全 PAH 加权 BaP_eq")
    axes[0].set_title("非甲基 PAH (毒性当量 BaP_eq)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("全球年排放总量 (Mg/yr)")
    axes[0].set_xlabel("年份")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].plot(g_meth.index, g_meth.values, color="#1f77b4", lw=2.4,
                 label="甲基 10 种 (母体 TEF 加权)")
    axes[1].set_title("甲基 PAH (母体 TEF 加权 BaP_eq)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("全球年排放总量 (Mg/yr)")
    axes[1].set_xlabel("年份")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("全球 PAH 排放时间序列 (1980–2021)：非甲基 vs 甲基",
                 fontsize=14, fontweight="bold")
    out = os.path.join(cfg.FIG_DIR, "Figure_trend_nonmethyl_vs_methyl.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_dose_compare():
    """甲基 vs 非甲基 的 RCS 剂量-反应对比: 行=性别, 列=暴露口径。"""
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=DPI, sharey=False)
    colors = {"female": "#d62728", "male": "#1f77b4"}
    exp_specs = [("log2_pah", "非甲基 BaP_eq (TEF 加权)"),
                 ("log2_methyl", "甲基 BaP_eq (母体 TEF 加权)")]

    for r, sex in enumerate(["female", "male"]):
        for c, (exp_col, exp_label) in enumerate(exp_specs):
            ax = axes[r][c]
            df, x_ref = rcs_dose(panel, sex, exp_col)
            ax.fill_between(df["x"], df["lo"], df["hi"],
                            color=colors[sex], alpha=0.18, label="95% CI")
            ax.plot(df["x"], df["y"], color=colors[sex], lw=2.4,
                    label=f"{sex} (RCS)")
            ax.axhline(0.0, color="grey", lw=1.0, ls="--")
            ax.axvline(x_ref, color="black", lw=0.8, ls=":", alpha=0.6)
            ax.set_xlabel(f"log2 暴露 ({exp_label})")
            ax.set_ylabel("相对中位暴露的 log(ASIR) 偏效应")
            ax.set_title(f"{exp_label} — {sex}", fontsize=11, fontweight="bold")
            ax.legend(loc="upper left")
            ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("剂量-反应对比：非甲基 vs 甲基 PAH 暴露与甲状腺癌 ASIR\n"
                 "(双向固定效应 + RCS，参考点 = 中位暴露)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(cfg.FIG_DIR, "Figure_dose_response_nonmethyl_vs_methyl.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_trend_overlay():
    """图3: 同一坐标轴下 1980-2021 并联展示 非甲基 vs 甲基 (归一化到 1980=100, 便于直接对比趋势)。"""
    nonm = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_gems.csv"))
    meth = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_methyl.csv"))
    all40 = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", "country_exposure_all40.csv"))

    g_nonm = nonm.groupby("year")["bap_eq_gems"].sum()
    g_meth = meth.groupby("year")["bap_eq_methyl"].sum()
    g_all40 = all40.groupby("year")["bap_eq_all40"].sum()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), dpi=DPI)

    # 上: 绝对量 (log y 轴, 让数量级相差的两条线都能看清)
    ax = axes[0]
    ax.plot(g_nonm.index, g_nonm.values, color="#d62728", lw=2.4,
            label="非甲基 30 种 BaP_eq (TEF 加权)")
    ax.plot(g_meth.index, g_meth.values, color="#1f77b4", lw=2.4,
            label="甲基 10 种 (母体 TEF 加权)")
    ax.plot(g_all40.index, g_all40.values, color="#7f7f7f", lw=1.6, ls="--",
            label="40 种全 PAH 加权 BaP_eq")
    ax.set_yscale("log")
    ax.set_ylabel("全球年排放总量 (Mg/yr, 对数轴)")
    ax.set_xlabel("年份")
    ax.set_title("全球 PAH 排放时间序列 (1980–2021) —— 两套数据集绝对量",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)

    # 下: 归一化到 1980=100, 直接比较相对变化趋势
    ax = axes[1]
    ax.plot(g_nonm.index, g_nonm.values / g_nonm.values[0] * 100,
            color="#d62728", lw=2.4, label="非甲基 30 种 BaP_eq (1980=100)")
    ax.plot(g_meth.index, g_meth.values / g_meth.values[0] * 100,
            color="#1f77b4", lw=2.4, label="甲基 10 种 (1980=100)")
    ax.plot(g_all40.index, g_all40.values / g_all40.values[0] * 100,
            color="#7f7f7f", lw=1.6, ls="--", label="40 种全 PAH 加权 (1980=100)")
    ax.axhline(100, color="grey", lw=1.0, ls=":")
    ax.set_ylabel("相对 1980 年的指数 (=100)")
    ax.set_xlabel("年份")
    ax.set_title("归一化比较：非甲基 vs 甲基的相对变化趋势",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("全球 PAH 排放 1980–2021：非甲基 vs 甲基（两套数据集）",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(cfg.FIG_DIR, "Figure3_pah_exposure_timeline_two_datasets.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_exposure_disease():
    """核心图3: 暴露(三套 TEF 口径) × 感染/发病(甲状腺癌 ASIR) 的剂量-反应关联。
    行=性别, 列=三套暴露口径 (非甲基/甲基/40种全), 每格 = RCS 剂量-反应曲线 + 95% CI。
    """
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    colors = {"female": "#d62728", "male": "#1f77b4"}
    # (列名, 标题)
    exp_specs = [("log2_pah", "非甲基 30 种 BaP_eq\n(母体 TEF 加权)"),
                 ("log2_methyl", "甲基 10 种 BaP_eq\n(母体 TEF 加权)"),
                 ("log2_all40", "甲基+非甲基 40 种\n全 PAH 加权 BaP_eq")]

    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=DPI, sharey=True)
    for r, sex in enumerate(["female", "male"]):
        for c, (exp_col, exp_label) in enumerate(exp_specs):
            ax = axes[r][c]
            df, x_ref = rcs_dose(panel, sex, exp_col)
            ax.fill_between(df["x"], df["lo"], df["hi"],
                            color=colors[sex], alpha=0.18, label="95% CI")
            ax.plot(df["x"], df["y"], color=colors[sex], lw=2.6,
                    label=f"{'女' if sex == 'female' else '男'} (RCS)")
            ax.axhline(0.0, color="grey", lw=1.0, ls="--")
            ax.axvline(x_ref, color="black", lw=0.8, ls=":", alpha=0.6)
            ax.grid(True, linestyle="--", alpha=0.3)
            if r == 0:
                ax.set_title(exp_label, fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel("相对中位暴露的\nlog(ASIR) 偏效应")
            ax.set_xlabel("log2 暴露量 (BaP_eq, lag10-15)")
            if r == 0 and c == 0:
                ax.legend(loc="upper left", fontsize=9)

    fig.suptitle("图3  暴露与甲状腺癌发病的剂量-反应关联\n"
                 "(三套 TEF 加权暴露口径 × 男女, 双向固定效应 + RCS, 参考点 = 中位暴露)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(cfg.FIG_DIR, "Figure3_exposure_disease_dose_response.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    cfg.ensure_dirs()
    fig_exposure_disease()
    fig_trend()
    fig_dose_compare()
    fig_trend_overlay()


if __name__ == "__main__":
    main()
