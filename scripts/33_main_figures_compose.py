"""
33_main_figures_compose.py — 合成论文主文图 Main Figure 1 / Main Figure 2 并输出逐 Panel 源数据

依据 `output/PDF图要求清单.md` (从《大框架》PDF §7/§7.3/§9.3 提取)：

  Main Figure 1 (数据链 + 全球空间格局)
    A  数据链流程图 (矢量, 无统计源数据)
    B  与 2021 结局匹配的 5-10 年滞后人口加权 BaP-eq 世界地图 (对数色阶/缺失灰/色盲友好)
    C  2021 甲状腺癌 ASIR 世界地图 (同投影/同边界/缺失灰)
    B,C 使用相同世界投影 (Robinson) 与相同国家边界 (Natural Earth 110m)。

  Main Figure 2 (模型泛化/解释/剂量反应/稳健性)
    A  5 模型在国家分组 CV 与时间留出中的 R²
    B  最佳模型 (MLP) SHAP beeswarm (全部 8 特征)
    C  固定效应 RCS 暴露-反应曲线 (95%CI), 2×3 网格 = 性别 × 三套口径 (无 rug, 布局同 Figure3)
    D  敏感性分析森林图

每个 Panel 单独输出源数据 CSV 至 output/paper_figures/source_data/，并附 README。

环境: 无 geopandas; 使用 cartopy.io.shapereader 读 Natural Earth shapefile; matplotlib 后端 Agg。
"""
import os
import importlib.util
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LogNorm

# ---- 载入配置 (文件以数字开头, 不能直接 import) ----
_BASE = os.path.dirname(os.path.abspath(__file__))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cfg = _load_module("cfg", os.path.join(_BASE, "00_config.py"))
mlm = _load_module("mlm", os.path.join(_BASE, "11_ml_models.py"))  # CONTINENT_MAP / make_pipeline
fe07 = _load_module("fe07", os.path.join(_BASE, "07_fe_adjusted.py"))  # rcs_basis

np.random.seed(cfg.SEED)
warnings.filterwarnings("ignore")

DPI = 300
EXP_CALIBERS = [
    ("log2_pah",    "Non-methyl 30", "bap_eq_gems",   "country_exposure_gems.csv"),
    ("log2_methyl", "Methyl 10",     "bap_eq_methyl", "country_exposure_methyl.csv"),
    ("log2_all40",  "All PAH 40",    "bap_eq_all40",  "country_exposure_all40.csv"),
]
OUTCOME_YEAR = 2021
LAG_LO, LAG_HI = cfg.LAG  # (10, 15) -> 窗口 = [y-15, y-10] -> [2006, 2011]

SRC_DIR = os.path.join(cfg.OUTPUT_DIR, "paper_figures", "source_data")
FIG_DIR = os.path.join(cfg.OUTPUT_DIR, "paper_figures")

# 色盲友好连续色阶
CMAP_MAP = "viridis"
MISSING_COLOR = "#d9d9d9"


# =========================================================================== #
# 通用: 目录
# =========================================================================== #
def ensure_dirs():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(SRC_DIR, exist_ok=True)


# =========================================================================== #
# 地图: 读 Natural Earth shapefile (ISO_A3 匹配 iso3), [可选值字典]
# =========================================================================== #
SHP_PATH = (r"C:\Users\admin\.local\share\cartopy\shapefiles\natural_earth\cultural"
            r"\ne_110m_admin_0_countries.shp")


def load_country_geoms():
    """返回 records: 每项 = {"iso3": str, "geom": geometry, "name": str}。"""
    from cartopy.io import shapereader
    reader = shapereader.Reader(SHP_PATH)
    out = []
    for rec in reader.records():
        geom = rec.geometry
        if geom is None:
            continue
        out.append({
            "iso3": str(rec.attributes.get("ISO_A3", "")).strip(),
            "name": str(rec.attributes.get("NAME", "")).strip(),
            "geom": geom,
        })
    return out


def lag_window_mean(expo_df, col, outcome_year=OUTCOME_YEAR):
    """按 iso3 汇总 lag10_15 窗口均值 (与面板 all40_lag10_15 口径一致)。"""
    lo, hi = outcome_year - LAG_HI, outcome_year - LAG_LO
    sub = expo_df[(expo_df["year"] >= lo) & (expo_df["year"] <= hi)]
    grp = sub.groupby("iso3", as_index=False)[col].mean()
    return grp.rename(columns={col: "value"})


def draw_country_map(ax, value_by_iso3, norm, cmap, title, cbar_label,
                     log_scale=False, cax=None):
    """在 ax (cartopy 投影) 上绘制国家 choropleth; 缺失填灰。"""
    import cartopy.crs as ccrs
    records = load_country_geoms()

    for rec in records:
        iso3 = rec["iso3"]
        if iso3 in value_by_iso3 and np.isfinite(value_by_iso3[iso3]):
            color = cmap(norm(value_by_iso3[iso3]))
        else:
            color = MISSING_COLOR
        try:
            ax.add_geometries(
                [rec["geom"]], crs=ccrs.PlateCarree(),
                facecolor=color, edgecolor="0.4", linewidth=0.2)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"skip geom {iso3}: {exc}")
            continue

    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    # 色条
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, orientation="horizontal", pad=0.02,
                      fraction=0.045, aspect=30)
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)


# =========================================================================== #
# MF1 - Panel A: 数据链流程图 (矢量)
# =========================================================================== #
def _box(ax, x, y, w, h, text, fc="#eaf1fb", ec="#2f5b94", fs=8):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                       linewidth=1.1, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, wrap=True, zorder=3)
    return (x + w, y + h / 2)


def _arrow(ax, p_start, p_end, text="", color="#555555"):
    a = FancyArrowPatch(p_start, p_end, arrowstyle="-|>", mutation_scale=13,
                        linewidth=1.2, color=color, zorder=1)
    ax.add_patch(a)
    if text:
        ax.text((p_start[0] + p_end[0]) / 2, (p_start[1] + p_end[1]) / 2 + 0.05,
                text, ha="center", va="bottom", fontsize=7, color=color, zorder=4)


def mf1_panel_a(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.text(0.05, 3.85, "A", fontsize=16, fontweight="bold", va="top")
    ax.text(0.5, 3.85, "Data pipeline and modelling chain",
            fontsize=10, fontweight="bold", va="top")
    ax.text(0.5, 3.55, "PAH emission inventories → population-weighted, 10–15-y lag exposure "
                       "→ thyroid-cancer ASIR + covariates → panel → FE + ML",
            fontsize=7.2, va="top", color="#333333")

    # 顶部一行: 数据源
    x0, y0, w, h = 0.3, 2.35, 2.0, 0.85
    p1 = _box(ax, x0, y0, w, h,
              "PAH emission inventories\n(GEMS v8.1, 1980–2021)\n"
              "Non-methyl 30 · Methyl 10 · All 40",
              fc="#eaf1fb", fs=7.5)
    p2 = _box(ax, x0 + 2.35, y0, w, h,
              "Gridded emissions\n→ population-weighted\nintensity (BaP-eq)",
              fc="#eaf1fb")
    p3 = _box(ax, x0 + 4.7, y0, w, h,
              "Country × year\n× sex panel\n(2000–2021)",
              fc="#eaf1fb")
    p4 = _box(ax, x0 + 7.05, y0, w, h,
              "Outcome: thyroid\ncancer ASIR / log-asir",
              fc="#eaf1fb")
    _arrow(ax, (min(p1[0], p2[0]) - 2.0, y0 + 0.5), (p2[0] - w - 0.05, y0 + 0.5), "")
    _box(ax, 0.3, 1.55, 2.0, 0.85, "Covariates\nGDP · urban · PM2.5\nUHC · overweight",
         fc="#fef3e2", ec="#b06a1f")
    _box(ax, 2.65, 1.55, 2.0, 0.85, "Lag-10–15 exposure\nlog2_pah / methyl / all40",
         fc="#eef7e6", ec="#3f7a1f")
    _box(ax, 5.0, 1.55, 2.0, 0.85, "Causal models\nTwo-way fixed effects\n+ RCS (per sex)",
         fc="#fdeaea", ec="#933b3b")
    _box(ax, 7.35, 1.55, 2.0, 0.85, "Predictive/NL models\nMLP + 4 benchmarks\nSHAP · ALE",
         fc="#f1eefb", ec="#5b3b93")

    _arrow(ax, (p4[0] + 0.05, y0 + 0.5), (7.35 + 2.0 + 0.02, 1.55 + 0.5), "")
    ax.text(8.55, 2.15, "path", ha="center", fontsize=6.5, color="#555555")

    # 底部一行: 两个模型输出的用途说明
    _box(ax, 5.0, 0.4, 2.0, 0.8,
         "→ Robust positive\nexposure–ASIR link\n(§7.2 Panel D)",
         fc="#fdeaea", ec="#933b3b", fs=7)
    _box(ax, 7.35, 0.4, 2.0, 0.8,
         "→ Predictive rank,\nnature of non-linearity\n(§7.2 Panel B/C)",
         fc="#f1eefb", ec="#5b3b93", fs=7)


# =========================================================================== #
# MF1 - Panel B / C 数据准备
# =========================================================================== #
def build_exposure_map():
    """返回 {caliber_col: {iso3: value}}, 及窗口字符串。"""
    res = {}
    for _panel_col, _label, _raw_col, fname in EXP_CALIBERS:
        df = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "gems", fname))
        grp = lag_window_mean(df, _raw_col)
        res[_panel_col] = dict(zip(grp["iso3"], grp["value"]))
    return res


def build_asir_map():
    df = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "asir_country.csv"))
    sub = df[df["year"] == OUTCOME_YEAR]
    out = {}
    for sex in ("female", "male"):
        d = sub[sub["sex"] == sex]
        out[sex] = dict(zip(d["iso3"], d["asir"]))
    return out


def source_map(df_long, path, cols):
    df_long.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  [src] {path}  ({len(df_long)} rows)")


def mf1_maps():
    import cartopy.crs as ccrs
    proj = ccrs.Robinson(central_longitude=0)

    expos = build_exposure_map()
    asirs = build_asir_map()
    window_str = f"{OUTCOME_YEAR - LAG_HI}–{OUTCOME_YEAR - LAG_LO}"

    # 主图用 All-40 口径 (Panel B)
    exp_main = expos["log2_all40"]
    exp_vals = np.array(list(exp_main.values()), dtype=float)
    exp_vals = exp_vals[np.isfinite(exp_vals)]
    vmin = float(np.percentile(exp_vals[exp_vals > 0] if np.any(exp_vals > 0) else exp_vals, 1))
    vmax = float(np.max(exp_vals))
    exp_norm = LogNorm(vmin=vmin, vmax=vmax)

    asir_vals = np.array(list(asirs["female"].values()), dtype=float)
    asir_vals = asir_vals[np.isfinite(asir_vals)]
    asir_norm = Normalize(vmin=float(np.min(asir_vals)), vmax=float(np.max(asir_vals)))

    fig = plt.figure(figsize=(15, 11), dpi=DPI)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.45], hspace=0.32, wspace=0.06)

    # Panel A (row 0, spans all)
    ax_a = fig.add_subplot(gs[0, :])
    mf1_panel_a(ax_a)

    # Panel B (row 1, left) — 投影必须与 C 相同
    ax_b = fig.add_subplot(gs[1, 0], projection=proj)
    draw_country_map(
        ax_b, exp_main, exp_norm, plt.get_cmap(CMAP_MAP),
        "B   Population-weighted BaP-eq exposure (All 40 PAHs)",
        f"BaP-eq (log scale), lag window {window_str}")

    # Panel C (row 1, right) — 同投影
    ax_c = fig.add_subplot(gs[1, 1], projection=proj)
    draw_country_map(
        ax_c, asirs["female"], asir_norm, plt.get_cmap(CMAP_MAP),
        "C   Thyroid cancer ASIR (2021, female)",
        "ASIR per 100,000 (2021)")

    fig.savefig(os.path.join(FIG_DIR, "Main_Figure_1.png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "Main_Figure_1.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Main_Figure_1 (.png/.pdf)")

    # ---- 源数据: B (三套口径), C (两种性别) ----
    for panel_col, label, _raw, _f in EXP_CALIBERS:
        d = expos[panel_col]
        rows = [{"iso3": k, "is_missing": int(k not in d or not np.isfinite(d[k])),
                 "raw_value": d.get(k, np.nan), "log2_value": np.log2(d[k]) if np.isfinite(d.get(k, np.nan)) else np.nan,
                 "caliber": label, "exposure_window": window_str,
                 "outcome_year": OUTCOME_YEAR} for k in exp_main]
        source_map(pd.DataFrame(rows),
                   os.path.join(SRC_DIR, f"mf1_panelB_pah_map_{label.replace(' ', '_').lower()}.csv"),
                   [])
    for sex in ("female", "male"):
        d = asirs[sex]
        rows = [{"iso3": k, "is_missing": int(k not in d or not np.isfinite(d[k])),
                 "asir": d.get(k, np.nan), "year": OUTCOME_YEAR, "sex": sex} for k in asirs[sex]]
        source_map(pd.DataFrame(rows),
                   os.path.join(SRC_DIR, f"mf1_panelC_asir_map_{sex}.csv"), [])


# =========================================================================== #
# MF2 - Panel A: 模型性能 (R², cv / time)
# =========================================================================== #
def mf2_panel_a():
    perf = pd.read_csv(os.path.join(cfg.TABLE_DIR, "table_ml_performance.csv"))
    models = perf["model"].tolist()
    schemes = [("cv", "Group CV"), ("time", "Time holdout")]
    x = np.arange(len(models))
    width = 0.8 / len(schemes)
    palette = ["#4c72b0", "#dd8452"]

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=DPI)
    for i, (pfx, label) in enumerate(schemes):
        col = f"{pfx}_r2"
        vals = perf[col].values
        bars = ax.bar(x + (i - (len(schemes) - 1) / 2) * width, vals, width,
                      label=label, color=palette[i])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, fontsize=8)
    ax.set_ylabel("R²", fontsize=9)
    ax.set_ylim(0, max(perf["cv_r2"].max(), perf["time_r2"].max()) * 1.18)
    ax.legend(fontsize=8)
    ax.set_title("A   Model generalisation (R²)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "mf2_panelA_performance.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return perf


def mf2_panel_a_source(perf):
    """聚合表 -> §9.3 字段; 若缓存缺失 fold 级, 以 'mean' 标注。"""
    rows = []
    for _, r in perf.iterrows():
        for scheme in ("cv", "time"):
            for metric, col in [("r2", "r2"), ("rmse", "rmse"), ("mae", "mae"),
                                ("spearman", "spearman")]:
                rows.append({
                    "model": r["model"], "validation_scheme": scheme,
                    "fold_id": "mean", "seed": cfg.SEED,
                    "metric": metric, "value": r[f"{scheme}_{col}"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SRC_DIR, "mf2_panelA_model_performance.csv"),
              index=False, encoding="utf-8-sig")
    print(f"  [src] mf2_panelA_model_performance.csv ({len(df)} rows)")


def mf2_panel_a_folds():
    """重跑嵌套 GroupKFold 提取 fold 级指标 (R-02 国家分组)。"""
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    panel["sex_female"] = (panel["sex"].str.lower() == "female").astype(int)
    feat_cols = list(cfg.ML_FEATURES)
    raw_needed = [c for c in feat_cols if c != "sex_female"]
    need = raw_needed + [cfg.ML_TARGET]
    data = panel.dropna(subset=need).copy().reset_index(drop=True)
    X, y, groups = data[feat_cols], data[cfg.ML_TARGET], data["iso3"]

    from sklearn.model_selection import GroupKFold, GridSearchCV
    outer = GroupKFold(n_splits=cfg.CV_OUTER_FOLDS)
    rows = []
    for name in cfg.ML_MODELS.keys():
        pipe, param_grid = mlm.make_pipeline(name)
        folds = []
        for fi, (tr_idx, te_idx) in enumerate(outer.split(X, y, groups)):
            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
            g_tr = groups.iloc[tr_idx]
            inner = GroupKFold(n_splits=cfg.CV_INNER_FOLDS)
            gs = GridSearchCV(pipe, param_grid, scoring="neg_root_mean_squared_error",
                              cv=inner.split(X_tr, y_tr, g_tr), n_jobs=1, refit=True)
            gs.fit(X_tr, y_tr)
            pred = gs.predict(X_te)
            r2, rmse, mae, sp = mlm._metrics(y_te, pred)
            rows.append({"model": name, "fold_id": fi, "r2": r2, "rmse": rmse,
                         "mae": mae, "spearman": sp, "seed": cfg.SEED})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SRC_DIR, "mf2_panelA_cv_folds.csv"),
              index=False, encoding="utf-8-sig")
    print(f"  [src] mf2_panelA_cv_folds.csv ({len(df)} rows)")


# =========================================================================== #
# MF2 - Panel B: SHAP beeswarm
# =========================================================================== #
def reconstruct_shap():
    """直接从缓存模型取 X_train (保留建模时的旧 log2_pah), 用稳定列匹配回 iso3/year/sex。

    `shap_values_detail.csv` 由 12_xai.py 依 `X_cached.iloc[explain_idx]` 生成, 因此特征值
    必须取缓存对象里的 X_train (建模后若重算过 log2_pah, 面板值会与缓存不一致)。其余与缓存
    一致的列用作 join key 还原样本标识。"""
    import joblib
    d = joblib.load(os.path.join(cfg.CACHE_DIR, "ml_best_model.pkl"))
    feat_cols = list(cfg.ML_FEATURES)
    X_cached = d["X_train"][feat_cols].reset_index(drop=True)

    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    panel["sex_female"] = (panel["sex"].str.lower() == "female").astype(int)
    raw_needed = [c for c in feat_cols if c != "sex_female"]
    need = raw_needed + [cfg.ML_TARGET]
    data = panel.dropna(subset=need).copy().reset_index(drop=True)
    train = data[data["year"] <= cfg.TIME_SPLIT_TRAIN_MAX].reset_index(drop=True)

    # 挑出与缓存完全一致的稳定列 (被重算过的列如 log2_pah 会被剔除)
    stable = []
    for c in feat_cols:
        a = X_cached[c].values.astype(float)
        b = train[c].values.astype(float)
        if len(a) == len(b) and np.isclose(a, b, rtol=1e-9, atol=1e-12).all():
            stable.append(c)
    if len(stable) < 3:
        stable = [c for c in feat_cols if c != "log2_pah"]

    id_cols = [c for c in ["iso3", "year", "sex", "sex_female"] if c not in stable]
    map_df = train[stable + id_cols]
    g = map_df.groupby(stable).size()
    if (g > 1).any():
        return None, f"稳定列 {stable} 无法唯一匹配样本标识 (存在 {int((g > 1).sum())} 组重复)"

    X_key = X_cached[stable].assign(_row=np.arange(len(X_cached)))
    id_map = X_key.merge(map_df, on=stable, how="left").sort_values("_row").reset_index(drop=True)
    if id_map["iso3"].isna().any():
        return None, f"{int(id_map['iso3'].isna().sum())} 行在稳定列上无匹配"

    rng = np.random.RandomState(cfg.SEED)
    n_explain = min(400, len(X_cached))
    explain_idx = rng.choice(len(X_cached), size=n_explain, replace=False)

    # 特征值用缓存(旧) log2_pah, 与 SHAP 明细严格对齐
    feats_exp = X_cached.iloc[explain_idx].reset_index(drop=True)
    ids = id_map[["iso3", "year", "sex", "sex_female"]].iloc[explain_idx].reset_index(drop=True)
    return (feats_exp, ids, feat_cols), "ok"


def mf2_panel_b():
    """标准 SHAP beeswarm: x = SHAP 值, y = 特征(按重要性降序), 颜色 = 特征原值。

    采用经典 SHAP summary 布局 (x=SHAP 值)。SHAP 值在 8 特征间可比, 不会因 year≈2000 vs
    log2_pah≈−13~13 等值域差异被挤成一条竖带; 颜色对每个特征按其自身 min-max 归一化。"""
    detail = pd.read_csv(os.path.join(cfg.TABLE_DIR, "shap_values_detail.csv"),
                         encoding="utf-8-sig")
    imp = pd.read_csv(os.path.join(cfg.TABLE_DIR, "shap_values.csv")).set_index("feature")["shap_value"]
    recons, status = reconstruct_shap()
    if status != "ok":
        print(f"[WARN] SHAP beeswarm 跳过: {status}")
        return None, None

    feats_exp, id_map, feat_cols = recons
    if len(detail) != len(feats_exp):
        print(f"[WARN] SHAP beeswarm 跳过: 明细 {len(detail)} 行 != 还原 {len(feats_exp)} 行")
        return None, None

    order = imp.sort_values(ascending=False).index.tolist()  # 重要性降序, 顶部最重要
    n = len(order)
    positions = np.arange(n)[::-1]      # 顶部特征取最大 y
    rng = np.random.RandomState(cfg.SEED)
    cmap = plt.get_cmap("RdBu_r")

    all_shap = detail.values.astype(float)
    xmin = float(np.min(all_shap))
    xmax = float(np.max(all_shap))
    pad = 0.08 * (xmax - xmin)

    fig, ax = plt.subplots(figsize=(9.0, 0.52 * n + 1.8), dpi=DPI)
    for pos, feat in zip(positions, order):
        sh = detail[feat].values.astype(float)
        fv = feats_exp[feat].values.astype(float)
        # 颜色按该特征自身极值归一化 (0.0 -> 蓝, 1.0 -> 红)
        vmin, vmax = float(np.nanmin(fv)), float(np.nanmax(fv))
        if not np.isfinite(vmin) or vmin == vmax:
            vmin, vmax = vmin - 1.0, vmax + 1.0
        cnorm = Normalize(vmin, vmax)
        colors = cmap(cnorm(fv))
        jitter = rng.uniform(-0.30, 0.30, size=len(sh))
        ax.scatter(sh, pos + jitter, c=colors, s=14, alpha=0.78,
                   linewidths=0, edgecolors="none")
        # 行右侧标注 mean|SHAP|
        ax.text(xmax + pad * 0.35, pos, f"mean|SHAP| = {imp[feat]:.3f}",
                fontsize=7.5, va="center", ha="left", color="0.35")

    ax.set_yticks(positions)
    ax.set_yticklabels(order, fontsize=9)
    ax.axvline(0, color="grey", lw=0.9, ls=":")
    ax.set_xlim(xmin - pad * 0.25, xmax + pad * 6.0)   # 右侧留白给文字
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("SHAP value (contribution to log-ASIR prediction)", fontsize=9)
    ax.set_title("B   SHAP beeswarm (best model: MLP)", fontsize=10, fontweight="bold", pad=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)

    sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.03, aspect=28)
    cb.set_label("Feature value (low → high, scaled per feature)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(FIG_DIR, "mf2_panelB_shap_beeswarm.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return (feats_exp, id_map, feat_cols, detail, order), "ok"


def mf2_panel_b_source(recons):
    feats_exp, id_map, feat_cols, detail, order = recons
    rows = []
    for i in range(len(detail)):
        for feat in feat_cols:
            rows.append({
                "row_id": i, "iso3": id_map["iso3"].iloc[i],
                "year": id_map["year"].iloc[i], "sex": id_map["sex"].iloc[i],
                "feature": feat,
                "feature_value": feats_exp[feat].iloc[i],
                "shap_value": detail[feat].iloc[i],
                "prediction_split": "time_train_holdout (year <= 2016)",
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SRC_DIR, "mf2_panelB_shap_beeswarm.csv"),
              index=False, encoding="utf-8-sig")
    print(f"  [src] mf2_panelB_shap_beeswarm.csv ({len(df)} rows)")


# =========================================================================== #
# MF2 - Panel C: 暴露-反应曲线 (FE-RCS 主 + ALE 对比) + rug
# =========================================================================== #
def _load_rcs_helper():
    """动态加载 29_figures_v2 的 rcs_dose, 保证三口径 RCS 与 Figure3 同源。"""
    import importlib.util
    base = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("_fig29", os.path.join(base, "29_figures_v2.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mf2_panel_c():
    """暴露-反应曲线: 2×3 网格 = 行(性别) × 列(三套口径), 与 Figure3_exposure_disease 完全同布局。

    行固定为 女/男, 列固定为 非甲基/甲基/合并, sharey 便于横向比较口径、纵向比较性别。
    每格 = 双向固定效应 + RCS 的偏效应曲线 + 95%CI + 中位参考点竖线 + 0 基线。
    注: 与参考图一致, 此处不加 rug (原参考 Figure3_exposure_disease 无 rug, 避免下方灰带)。
    """
    panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
    fig29 = _load_rcs_helper()

    colors = {"female": "#d62728", "male": "#1f77b4"}
    sex_labels = {"female": "Female", "male": "Male"}
    calibers = [("log2_pah", "Non-methyl 30 PAHs\n(TEF weighted)"),
                ("log2_methyl", "Methyl 10 PAHs\n(TEF weighted)"),
                ("log2_all40", "Combined 40 PAHs\n(full BaP-eq weighted)")]

    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=DPI, sharey=True)
    rows = []

    for r, sex in enumerate(["female", "male"]):
        for c, (exp_col, exp_label) in enumerate(calibers):
            ax = axes[r][c]
            if exp_col not in panel.columns:
                print(f"[WARN] Panel C 缺列 {exp_col}, 跳过")
                ax.axis("off")
                continue
            try:
                df, x_ref = fig29.rcs_dose(panel, sex, exp_col)
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] {exp_col}/{sex} rcs_dose 失败: {exc}")
                ax.axis("off")
                continue
            ax.fill_between(df["x"], df["lo"], df["hi"], color=colors[sex],
                            alpha=0.18, label="95% CI")
            ax.plot(df["x"], df["y"], color=colors[sex], lw=2.6,
                    label=f"{sex_labels[sex]} (RCS)")
            ax.axhline(0.0, color="grey", lw=1.0, ls="--")
            ax.axvline(x_ref, color="black", lw=0.8, ls=":", alpha=0.6)
            ax.grid(True, ls="--", alpha=0.3)

            for _, rr in df.iterrows():
                rows.append({"caliber": exp_col, "sex": sex, "method": "FE_RCS",
                             "exposure_grid": rr["x"], "estimate": rr["y"],
                             "lower95": rr["lo"], "upper95": rr["hi"],
                             "reference": float(x_ref)})

            if r == 0:
                ax.set_title(exp_label, fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{sex_labels[sex]}\npartial effect on log(ASIR)\n(rel. to median)",
                              fontsize=9)
            ax.set_xlabel("log2(BaP-eq, lag 10–15)", fontsize=8.5)
            if r == 0 and c == 0:
                ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("C   Exposure–response (FE-RCS): 3 PAH calibers × sex",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "mf2_panelC_dose_response.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def mf2_panel_c_source(df):
    df.to_csv(os.path.join(SRC_DIR, "mf2_panelC_dose_response.csv"),
              index=False, encoding="utf-8-sig")
    print(f"  [src] mf2_panelC_dose_response.csv ({len(df)} rows)")


# =========================================================================== #
# MF2 - Panel D: 敏感性森林图
# =========================================================================== #
def mf2_panel_d():
    fp = pd.read_csv(os.path.join(cfg.TABLE_DIR, "forest_plot_data.csv"))
    done = fp[fp["status"] == "done"].copy()
    deferred = fp[fp["status"] == "deferred"].copy()

    def _label(r):
        parts = [str(r["sen_id"])]
        v = str(r.get("variant", ""))
        for a, b in [("（", "("), ("）", ")"), ("：", ":"), ("、", ","), ("；", ";")]:
            v = v.replace(a, b)
        v = "".join(ch if ord(ch) < 128 else " " for ch in v)   # 去非 ASCII, 防缺字形方框
        v = " ".join(v.split())
        if v:
            parts.append(v)
        if isinstance(r.get("sex"), str) and r["sex"]:
            parts.append(f"[{r['sex']}]")
        return "  ".join(parts)

    done["label"] = done.apply(_label, axis=1)
    done = done.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(done))

    fig, ax = plt.subplots(figsize=(7.5, max(5, 0.32 * len(done) + 1.2)), dpi=DPI)
    ax.axvline(0, color="grey", lw=1.2, ls="--", zorder=0)
    for yi, (_, r) in zip(y, done.iterrows()):
        color = "#d62728" if (pd.notna(r["p_value"]) and r["p_value"] < 0.05) else "#1f77b4"
        ax.plot([r["ci_lower"], r["ci_upper"]], [yi, yi], color=color, lw=2, zorder=1)
        ax.plot(r["beta"], yi, "o", color=color, ms=6, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(done["label"], fontsize=6.5)
    ax.set_xlabel("β (log2-PAH → log ASIR)", fontsize=9)
    title = "D   Sensitivity analysis (forest plot)"
    if not deferred.empty:
        title += "\n(deferred, not plotted: " + ", ".join(sorted(deferred["sen_id"].astype(str).unique())) + ")"
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    handles = [plt.Line2D([0], [0], color="#d62728", marker="o", lw=2, label="p < 0.05"),
               plt.Line2D([0], [0], color="#1f77b4", marker="o", lw=2, label="p ≥ 0.05")]
    ax.legend(handles=handles, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "mf2_panelD_sensitivity_forest.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return done, deferred


def mf2_panel_d_source(done, deferred):
    def _label(r):
        parts = [str(r["sen_id"])]
        v = str(r.get("variant", ""))
        for a, b in [("（", "("), ("）", ")"), ("：", ":"), ("、", ","), ("；", ";")]:
            v = v.replace(a, b)
        v = "".join(ch if ord(ch) < 128 else " " for ch in v)
        v = " ".join(v.split())
        if v:
            parts.append(v)
        if isinstance(r.get("sex"), str) and r["sex"]:
            parts.append(f"[{r['sex']}]")
        return "  ".join(parts)

    rows = []
    for _, r in done.iterrows():
        rows.append({
            "analysis_id": r["sen_id"],
            "label": _label(r),
            "description": r["description"],
            "estimate": r["beta"], "lower95": r["ci_lower"], "upper95": r["ci_upper"],
            "P": r["p_value"], "n_countries": r["n_countries"], "n_obs": r["n_obs"],
            "sex": r.get("sex", ""), "status": r["status"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SRC_DIR, "mf2_panelD_sensitivity_forest.csv"),
              index=False, encoding="utf-8-sig")
    print(f"  [src] mf2_panelD_sensitivity_forest.csv ({len(df)} rows)")


# =========================================================================== #
# MF2: 四 Panel 合成 (从已存单图重排)
# =========================================================================== #
def compose_mf2():
    panel_files = [
        "mf2_panelA_performance.png",
        "mf2_panelB_shap_beeswarm.png",
        "mf2_panelC_dose_response.png",
        "mf2_panelD_sensitivity_forest.png",
    ]
    imgs = [plt.imread(os.path.join(FIG_DIR, f)) for f in panel_files]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5), dpi=DPI)
    for im, ax in zip(imgs, axes.ravel()):
        ax.imshow(im)
        ax.axis("off")
    fig.tight_layout(pad=0.8)
    fig.savefig(os.path.join(FIG_DIR, "Main_Figure_2.png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "Main_Figure_2.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved Main_Figure_2 (.png/.pdf)")


# =========================================================================== #
# 补充: 三套口径暴露世界地图 (满足"地图也覆盖三组口径")
# =========================================================================== #
def supp_exposure_map_3caliber():
    import cartopy.crs as ccrs
    expos = build_exposure_map()
    window_str = f"{OUTCOME_YEAR - LAG_HI}–{OUTCOME_YEAR - LAG_LO}"
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=DPI,
                             subplot_kw={"projection": ccrs.Robinson(central_longitude=0)})
    for ax, (panel_col, label, _raw, _f) in zip(axes, EXP_CALIBERS):
        d = expos[panel_col]
        vals = np.array(list(d.values()), dtype=float)
        vals = vals[np.isfinite(vals)]
        vals = vals[vals > 0] if np.any(vals > 0) else vals
        norm = LogNorm(vmin=float(np.min(vals)), vmax=float(np.max(vals)))
        draw_country_map(ax, d, norm, plt.get_cmap(CMAP_MAP), label,
                         f"BaP-eq (log), lag {window_str}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_supp_map_exposure_3caliber.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_supp_map_exposure_3caliber.png")


def write_readme():
    txt = """# Main Figure source data (global PAH–thyroid cancer study)

Seed/analysis: %(seed)s ; analysis period 2000-2021 ; lag10-15 (%(lag)s).
Each CSV is independent source data for one panel (PDF §9.3).

## mf1_panelB_pah_map_*.csv
- One row per country (ISO3) in the target outcome year %(year)s.
- Display value = population-weighted BaP-eq exposure, lag window %(win)s (mean of years %(win)s).
- Columns: iso3, is_missing, raw_value (BaP-eq), log2_value, caliber, exposure_window, outcome_year.
- Three calibers: nonmethyl/methyl/all40. Panel B of Main Figure 1 shows the ALL-40 caliber.
- Built from output/gems/country_exposure_*.csv.

## mf1_panelC_asir_map_{female,male}.csv
- One row per country; ASIR (per 100,000) for outcome year %(year)s.
- Columns: iso3, is_missing, asir, year, sex.

## mf2_panelA_model_performance.csv
- Aggregate metrics per model per validation scheme (mean over GroupKFold folds).
- Columns: model, validation_scheme, fold_id (= 'mean'), seed, metric, value.
- Note: fold-level metrics are in mf2_panelA_cv_folds.csv.

## mf2_panelA_cv_folds.csv
- Re-run of nested GroupKFold (R-02, grouped by country) capturing per-fold metrics.
- Columns: model, fold_id, r2, rmse, mae, spearman, seed.

## mf2_panelB_shap_beeswarm.csv
- One row per (explained sample x feature). Best model = MLP, time-train-holdout sample (year<=2016).
- Columns: row_id, iso3, year, sex, feature, feature_value, shap_value, prediction_split.
- Reconstructed from panel_covariates.csv + cached SHAP matrix (shap_values_detail.csv).

## mf2_panelC_dose_response.csv
- FE-RCS partial-effect curve (2x3 grid: sex x caliber), no rug / no ML-ALE overlay, layout identical to Figure3_exposure_disease_dose_response.
- Columns: caliber (log2_pah/log2_methyl/log2_all40), sex, method (=FE_RCS), exposure_grid, estimate, lower95, upper95, reference.
- Panel C uses a 2-row (female/male) x 3-column (non-methyl/methyl/combined) grid, shared y-axis.

## mf2_panelD_sensitivity_forest.csv
- Sensitivity estimate forest-plot data.
- Columns: analysis_id, label, description, estimate, lower95, upper95, P, n_countries, n_obs, sex, status.
""" % {"seed": cfg.SEED, "lag": cfg.LAG, "year": OUTCOME_YEAR, "win": f"{OUTCOME_YEAR - LAG_HI}–{OUTCOME_YEAR - LAG_LO}"}
    with open(os.path.join(SRC_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("  [src] README.md")


# =========================================================================== #
# 主流程
# =========================================================================== #
def main():
    ensure_dirs()
    print("=" * 70)
    print("Main Figure 1")
    mf1_maps()
    print("\nMain Figure 2")
    perf = mf2_panel_a()
    mf2_panel_a_source(perf)
    recons, st = mf2_panel_b()
    if st == "ok":
        mf2_panel_b_source(recons)
    rcs = mf2_panel_c()
    mf2_panel_c_source(rcs)
    done, deferred = mf2_panel_d()
    mf2_panel_d_source(done, deferred)
    # 用户要求不合成排版, 仅交付四张独立 Panel 单图
    print("\nSupplementary / coverage")
    supp_exposure_map_3caliber()
    # 现有 mf2_panelA_cv_folds.csv 已生成, 跳过重复的耗时段
    write_readme()
    print("\nDONE. Figures in", FIG_DIR, "; source data in", SRC_DIR)


if __name__ == "__main__":
    main()
