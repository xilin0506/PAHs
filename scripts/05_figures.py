"""
05_figures.py — 核心图表 (分析指南 §8 交付图集)

保留原有:
  Figure1_B: BaP 全球空间分布 (log 色阶, 纯 matplotlib 网格, 不用 cartopy feature)
  Fig_exposure_vs_asir: log2_pah vs log_asir 散点 (分性别 + 线性拟合)

新增 (SubTask 10.1):
  Figure1_BaP_eq_Map_2020    : BaP_eq 毒性当量空间分布 (四化合物 TEF 加权)
  Figure2_ASIR_distribution  : 各国 female/male ASIR 分布 (按大洲箱线 + 直方图)
  Figure3_dose_response_ALE  : log2_pah 的 ALE 剂量-反应曲线 (含 CI)
  Figure4_model_performance  : 5 模型 cv/time/region 验证性能柱状对比
  Figure5_SHAP_importance    : SHAP 全局重要性水平条形图
  Figure6_sensitivity_forest : 敏感性分析森林图
"""
import os
import importlib.util
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FormatStrFormatter
import xarray as xr

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

np.random.seed(cfg.SEED)
DPI = 150
THRESHOLD = 1e-12  # tonnes/cell -> 视为背景


def _load_continent_map():
    """从 11_ml_models.py 动态载入 CONTINENT_MAP (ISO3 -> continent)。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_ml_models.py")
    try:
        spec = importlib.util.spec_from_file_location("_ml_models", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return dict(getattr(mod, "CONTINENT_MAP", {}))
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"could not load CONTINENT_MAP: {exc}")
        return {}


def fig_pah_map(year=2020):
    nc_path = cfg.compound_nc_path(cfg.TARGET_COMPOUND, year)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = xr.open_dataset(nc_path)
    lon = ds["lon"].values
    lat = ds["lat"].values
    emis = ds["emissions"].values.astype(np.float64)
    ds.close()

    emis[emis < THRESHOLD] = np.nan
    total = np.nansum(emis)

    fig, ax = plt.subplots(figsize=(16, 8), dpi=DPI)
    vmin = THRESHOLD
    vmax = np.nanmax(emis)
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin * 10
    mesh = ax.pcolormesh(lon, lat, emis, cmap="YlOrRd",
                         norm=LogNorm(vmin=vmin, vmax=vmax),
                         shading="auto", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.1, shrink=0.8)
    cbar.set_label("tonnes/grid-cell/yr", fontsize=11)
    cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.1e"))
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_title(f"BaP Global Emissions - {year}\nTotal: {total:,.0f} tonnes/yr",
                 fontsize=14, fontweight="bold")

    out = os.path.join(cfg.FIG_DIR, f"Figure1_B_PAH_Map_BaP_{year}.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_exposure_vs_asir():
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_main.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=DPI, sharey=True)
    for ax, sex, color in zip(axes, ["female", "male"], ["#d62728", "#1f77b4"]):
        sub = panel[panel["sex"] == sex]
        x = sub["log2_pah"].values
        y = sub["log_asir"].values
        ax.scatter(x, y, s=8, alpha=0.3, color=color, edgecolors="none")
        # 线性拟合
        if len(x) > 2:
            b1, b0 = np.polyfit(x, y, 1)
            xs = np.linspace(np.nanmin(x), np.nanmax(x), 100)
            ax.plot(xs, b0 + b1 * xs, color="black", lw=2,
                    label=f"slope={b1:.3f}")
            ax.legend(loc="upper left")
        ax.set_title(f"{sex}  (n={len(sub)})")
        ax.set_xlabel("log2(PAH exposure, lag10-15)")
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0].set_ylabel("log(ASIR + 1e-6)")
    fig.suptitle("BaP Exposure vs Thyroid Cancer ASIR (2000-2021)",
                 fontsize=14, fontweight="bold")
    out = os.path.join(cfg.FIG_DIR, "Fig_exposure_vs_asir_BaP.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ============================================================================
# 新增图 (SubTask 10.1)
# ============================================================================

def fig_bap_eq_map(year=2020):
    """BaP_eq 毒性当量空间分布 (四化合物 TEF 加权, 复用 exposure 合成逻辑)。"""
    lon = lat = None
    bap_eq = None
    used = []
    for comp, meta in cfg.COMPOUNDS.items():
        nc_path = cfg.compound_nc_path(comp, year)
        if not os.path.isfile(nc_path):
            warnings.warn(f"missing nc for {comp} {year}: {nc_path}")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = xr.open_dataset(nc_path)
        if lon is None:
            lon = ds["lon"].values
            lat = ds["lat"].values
        emis = ds["emissions"].values.astype(np.float64)
        ds.close()
        tef = float(meta["tef"])
        contrib = emis * tef
        bap_eq = contrib if bap_eq is None else bap_eq + contrib
        used.append(f"{comp}(TEF={tef:g})")

    if bap_eq is None:
        raise FileNotFoundError("no compound nc available for BaP_eq map")

    bap_eq[bap_eq < THRESHOLD] = np.nan
    total = np.nansum(bap_eq)

    fig, ax = plt.subplots(figsize=(16, 8), dpi=DPI)
    vmin = THRESHOLD
    vmax = np.nanmax(bap_eq)
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin * 10
    mesh = ax.pcolormesh(lon, lat, bap_eq, cmap="YlOrRd",
                         norm=LogNorm(vmin=vmin, vmax=vmax),
                         shading="auto", rasterized=True)
    cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.1, shrink=0.8)
    cbar.set_label("BaP-eq tonnes/grid-cell/yr", fontsize=11)
    cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.1e"))
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_title(
        f"BaP-eq Toxic-Equivalent Emissions - {year}\n"
        f"TEF-weighted [{', '.join(used)}]  |  Total: {total:,.0f} BaP-eq tonnes/yr",
        fontsize=13, fontweight="bold")

    out = os.path.join(cfg.FIG_DIR, "Figure1_BaP_eq_Map_2020.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_asir_distribution(year=2021):
    """各国 female/male ASIR 分布: 按大洲分组箱线 + 全球直方图。"""
    asir = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "asir_country.csv"))
    sub = asir[asir["year"] == year].copy()
    if sub.empty:
        # 回退到最新可用年
        year = int(asir["year"].max())
        sub = asir[asir["year"] == year].copy()
    cont_map = _load_continent_map()
    sub["continent"] = sub["iso3"].map(cont_map).fillna("Other")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=DPI)
    sexes = ["female", "male"]
    colors = {"female": "#d62728", "male": "#1f77b4"}

    # 左: 直方图 (全球各国 ASIR)
    ax_h = axes[0]
    for sex in sexes:
        vals = sub.loc[sub["sex"] == sex, "asir"].dropna().values
        ax_h.hist(vals, bins=30, alpha=0.5, color=colors[sex],
                  label=f"{sex} (n={len(vals)})", edgecolor="white")
    ax_h.set_xlabel("ASIR (per 100,000)")
    ax_h.set_ylabel("Number of countries")
    ax_h.set_title(f"Global Country-level ASIR Histogram ({year})")
    ax_h.legend()
    ax_h.grid(True, linestyle="--", alpha=0.3)

    # 右: 按大洲分组箱线 (female / male 并排)
    ax_b = axes[1]
    order = ["Asia", "Europe", "Africa", "NorthAmerica",
             "SouthAmerica", "Oceania", "Other"]
    present = [c for c in order if c in set(sub["continent"])]
    positions = np.arange(len(present))
    width = 0.35
    for i, sex in enumerate(sexes):
        data = [sub[(sub["continent"] == c) & (sub["sex"] == sex)]["asir"].dropna().values
                for c in present]
        # 避免空数组导致 boxplot 报错
        data = [d if len(d) else np.array([np.nan]) for d in data]
        pos = positions + (i - 0.5) * width
        bp = ax_b.boxplot(data, positions=pos, widths=width * 0.9,
                          patch_artist=True, showfliers=False,
                          medianprops=dict(color="black"))
        for box in bp["boxes"]:
            box.set(facecolor=colors[sex], alpha=0.55)
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels(present, rotation=30, ha="right")
    ax_b.set_ylabel("ASIR (per 100,000)")
    ax_b.set_title(f"ASIR by Continent and Sex ({year})")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[s], alpha=0.55)
               for s in sexes]
    ax_b.legend(handles, sexes, loc="upper right")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f"Thyroid Cancer ASIR Distribution Across Countries ({year})",
                 fontsize=14, fontweight="bold")
    out = os.path.join(cfg.FIG_DIR, "Figure2_ASIR_distribution.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_dose_response_ale():
    """log2_pah 的 ALE 剂量-反应曲线 (含 CI 阴影)。"""
    ale = pd.read_csv(os.path.join(cfg.TABLE_DIR, "ale_curve.csv"))
    ale = ale.sort_values("grid_point")
    x = ale["grid_point"].values
    y = ale["ale_estimate"].values
    lo = ale["lower_ci"].values
    hi = ale["upper_ci"].values

    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=DPI)
    ax.fill_between(x, lo, hi, color="#1f77b4", alpha=0.22, label="95% CI")
    ax.plot(x, y, color="#1f77b4", lw=2.2, marker="o", ms=4,
            label="ALE estimate")
    ax.axhline(0.0, color="grey", lw=1, ls="--")

    # RCS 拟合示意: 取表 s10 的 female linear_beta 画线性参考斜率 (以曲线中点为锚)
    try:
        s10 = pd.read_csv(os.path.join(cfg.TABLE_DIR, "table_s10_rcs_nonlinearity.csv"))
        row = s10[s10["sex"] == "female"]
        if row.empty:
            row = s10
        beta = float(row["linear_beta"].iloc[0])
        x0 = np.median(x)
        y0 = np.interp(x0, x, y)
        ax.plot(x, y0 + beta * (x - x0), color="#d62728", lw=1.6, ls="-.",
                label=f"RCS linear ref (beta={beta:.3f})")
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"RCS overlay skipped: {exc}")

    ax.set_xlabel("log2(PAH exposure, BaP-eq, lag10-15)")
    ax.set_ylabel("Accumulated Local Effect on log(ASIR)")
    ax.set_title("Dose-Response: ALE Curve for Main PAH Exposure",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)
    out = os.path.join(cfg.FIG_DIR, "Figure3_dose_response_ALE.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_dose_response_rcs():
    """FE 回归 + RCS 的剂量-反应曲线 (partial effect + 95% CI, 分性别)。

    这是「暴露-发病正相关」的核心主图, 数据来自 07 的 table_rcs_dose_response.csv
    (双向固定效应 + 国家聚类 SE 下的限制性立方样条偏效应)。
    与 fig_dose_response_ale 的区别: 后者是 ML 黑盒的 ALE, 本图是主分析口径。"""
    df = pd.read_csv(os.path.join(cfg.TABLE_DIR, "table_rcs_dose_response.csv"))
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=DPI)
    colors = {"female": "#d62728", "male": "#1f77b4"}
    labels = {"female": "Female", "male": "Male"}

    for sex in ["female", "male"]:
        sub = df[df["sex"] == sex].sort_values("log2_pah")
        x = sub["log2_pah"].values
        y = sub["partial_effect_log_asir"].values
        lo = sub["ci_lower"].values
        hi = sub["ci_upper"].values
        ax.fill_between(x, lo, hi, color=colors[sex], alpha=0.18,
                        label=f"{labels[sex]} 95% CI")
        ax.plot(x, y, color=colors[sex], lw=2.4, label=labels[sex])

    ax.axhline(0.0, color="grey", lw=1.1, ls="--")
    ax.set_xlabel("log2(PAH exposure, BaP-eq, lag10-15)")
    ax.set_ylabel("Partial effect on log(ASIR)\n(relative to median exposure)")
    ax.set_title("Dose-Response: PAH Exposure vs Thyroid Cancer ASIR\n"
                 "(two-way fixed effects + restricted cubic spline)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)
    out = os.path.join(cfg.FIG_DIR, "Figure3_RCS_dose_response.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_model_performance(metric="r2"):
    """5 模型 cv/time/region 三验证下 R^2 (或 RMSE) 分组柱状对比。"""
    perf = pd.read_csv(os.path.join(cfg.TABLE_DIR, "table_ml_performance.csv"))
    models = perf["model"].tolist()
    validations = [("cv", "Cross-validation"),
                   ("time", "Temporal hold-out"),
                   ("region", "Region hold-out")]
    metric = metric.lower()
    ylabel = "R²" if metric == "r2" else metric.upper()

    x = np.arange(len(models))
    n = len(validations)
    width = 0.8 / n
    palette = ["#4c72b0", "#dd8452", "#55a868"]

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=DPI)
    for i, (pfx, label) in enumerate(validations):
        col = f"{pfx}_{metric}"
        if col not in perf.columns:
            continue
        vals = perf[col].values
        bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width,
                      label=label, color=palette[i % len(palette)])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=7)
    if metric == "r2":
        ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.set_ylabel(ylabel)
    ax.set_title(f"ML Model Performance by Validation Scheme ({ylabel})",
                 fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    out = os.path.join(cfg.FIG_DIR, "Figure4_model_performance.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_shap_importance():
    """SHAP 全局重要性水平条形图 (按 mean|SHAP| 降序)。"""
    shap = pd.read_csv(os.path.join(cfg.TABLE_DIR, "shap_values.csv"))
    shap = shap.reindex(
        shap["shap_value"].abs().sort_values(ascending=True).index)
    feats = shap["feature"].tolist()
    vals = shap["shap_value"].abs().values

    fig, ax = plt.subplots(figsize=(9, 6), dpi=DPI)
    y = np.arange(len(feats))
    bars = ax.barh(y, vals, color="#55a868", edgecolor="white")
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                    va="center", ha="left", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(feats)
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_title("SHAP Global Feature Importance",
                 fontsize=14, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    ax.margins(x=0.12)
    out = os.path.join(cfg.FIG_DIR, "Figure5_SHAP_importance.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_sensitivity_forest():
    """敏感性分析森林图: beta 点 + 95%CI 横线, 参考线 x=0, deferred 单独标注。"""
    fp = pd.read_csv(os.path.join(cfg.TABLE_DIR, "forest_plot_data.csv"))
    done = fp[fp["status"] == "done"].copy()
    deferred = fp[fp["status"] == "deferred"].copy()

    def _label(r):
        parts = [str(r["sen_id"])]
        if isinstance(r.get("variant"), str) and r["variant"]:
            parts.append(str(r["variant"]))
        if isinstance(r.get("sex"), str) and r["sex"]:
            parts.append(f"[{r['sex']}]")
        return "  ".join(parts)

    done["label"] = done.apply(_label, axis=1)
    done = done.iloc[::-1].reset_index(drop=True)  # 顶部为 SEN-01
    y = np.arange(len(done))

    fig, ax = plt.subplots(figsize=(11, max(6, 0.42 * len(done) + 2)), dpi=DPI)
    ax.axvline(0.0, color="grey", lw=1.2, ls="--", zorder=0)
    for yi, (_, r) in zip(y, done.iterrows()):
        color = "#d62728" if (pd.notna(r["p_value"]) and r["p_value"] < 0.05) else "#1f77b4"
        ax.plot([r["ci_lower"], r["ci_upper"]], [yi, yi], color=color, lw=2, zorder=1)
        ax.plot(r["beta"], yi, "o", color=color, ms=6, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(done["label"], fontsize=8)
    ax.set_xlabel("beta (log2_pah coefficient on log_asir)")
    title = "Sensitivity Analysis Forest Plot"
    if not deferred.empty:
        dfr = ", ".join(sorted(deferred["sen_id"].astype(str).unique()))
        title += f"\n(deferred, not plotted: {dfr})"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    # 图例: 显著/非显著
    handles = [plt.Line2D([0], [0], color="#d62728", marker="o", lw=2, label="p < 0.05"),
               plt.Line2D([0], [0], color="#1f77b4", marker="o", lw=2, label="p >= 0.05")]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    out = os.path.join(cfg.FIG_DIR, "Figure6_sensitivity_forest.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def _safe(fn, *args, **kwargs):
    """执行图函数; 缺数据时打印警告跳过而不崩溃。"""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] {fn.__name__} skipped: {exc}")


def main():
    cfg.ensure_dirs()
    # 原有图 (保留)
    _safe(fig_pah_map, 2020)
    _safe(fig_exposure_vs_asir)
    # 新增图 (SubTask 10.1)
    _safe(fig_bap_eq_map, 2020)
    _safe(fig_asir_distribution, 2021)
    _safe(fig_dose_response_ale)
    _safe(fig_dose_response_rcs)
    _safe(fig_model_performance, "r2")
    _safe(fig_shap_importance)
    _safe(fig_sensitivity_forest)


if __name__ == "__main__":
    main()
