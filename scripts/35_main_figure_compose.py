"""
35_main_figure_compose.py — 合成论文主文图 (7-panel, A4 纵向, 仅保留「40 种总 PAH」口径)

依据用户初稿要求 (参考图 Main Figure 1/2 合并):
  - 版面: A4 纵向 (210×297 mm), 7 个 panel 自上而下布局
       A  数据链流程图        (整行)
       B  BaP-eq 暴露世界地图   | C  ASIR 世界地图 (2021, female)
       D  模型泛化 R²          | E  SHAP beeswarm (MLP)
       F  暴露-反应 RCS (lag10-15) | G  敏感性森林图
  - 口径取舍: **只保留 40 种总 PAH** (non-methyl / methyl / Cl/Br 均舍弃)。
       因此 B 用 all_pah_40, C 用 female, D-E 用现有, F 只用 log2_all40, G 用现有敏感性。
  - 样式: 面板角标用大写 (A–G), 深蓝圆角方块内白色字体, 置于各面板左上角外侧
       并与内部标题水平错开不重叠 (左列 a/b/d/f 更靠左); 横/纵坐标刻度与标签放大并统一。
  - 出两版: Arial 与 Times New Roman (均输出 .png/.pdf)。

数据全部来自 output/paper_figures/source_data/ 的逐 Panel CSV 与 related tables,
避免重跑耗时模型; 地图使用 Natural Earth 110m + cartopy。
"""
import os
import re
import importlib.util
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LogNorm

# ---- 载入配置 (数字开头文件不能直接 import) ----
_BASE = os.path.dirname(os.path.abspath(__file__))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cfg = _load_module("cfg", os.path.join(_BASE, "00_config.py"))

np.random.seed(cfg.SEED)
warnings.filterwarnings("ignore")

DPI = 300
A4 = (8.27, 11.69)  # 210 × 297 mm
FIG_DIR = os.path.join(cfg.OUTPUT_DIR, "paper_figures")
SRC = os.path.join(FIG_DIR, "source_data")
TBL = cfg.TABLE_DIR

CMAP_MAP = "viridis"
MISSING_COLOR = "#d9d9d9"
BLACK = "#000000"
NAVY = "#1F3864"

SHP_PATH = (r"C:\Users\admin\.local\share\cartopy\shapefiles\natural_earth\cultural"
            r"\ne_110m_admin_0_countries.shp")

# ---- 字体 / 全局样式 ----
FONT_VERSIONS = [
    ("ARIAL", "sans-serif", ["Arial"], "Main_Figure_A4_Arial"),
    ("TIMES", "serif", ["Times New Roman"], "Main_Figure_A4_TimesNewRoman"),
]

# all-40 RCS 的 P 值 (来自 output/tables/table_all40_rcs.csv)
RCS_P = {"female": (1.5e-05, 0.536), "male": (0.000435, 0.128)}


# =========================================================================== #
# 工具
# =========================================================================== #
def ensure_dirs():
    os.makedirs(FIG_DIR, exist_ok=True)


BADGE_W = 0.036   # 徽章宽 (figure 宽的比例)
BADGE_H = 0.022   # 徽章高 (figure 高的比例)


def panel_badge(fig, ax, letter, size=13.5, top=None):
    """绘制面板角标: 深蓝圆角方块内白色小写字母, 置于每个 axes 左上角「外侧」,
    与面板内部标题水平错开, 完全不重叠。左列 a/b/d/f 更靠左。
    top: 该面板的「视觉顶部」(figure 坐标)。默认取 axes 顶部, 但对多子图面板 (如 F)
         需显式传入整个面板的顶部, 使角标落在面板标题的同一行左侧。"""
    bbox = ax.get_position()
    if top is None:
        top = bbox.y1
    ty = min(top + 0.013, 0.983)   # 方块中心落在标题行, 顶部不超出图边界
    # 方块右缘紧贴 axes 左缘外侧; 左列 a/b/d/f 额外向左移, 确保不与标题重叠
    shift = BADGE_W * 1.05 if bbox.x0 < 0.5 else 0.0
    center = bbox.x0 - 0.005 - shift - BADGE_W * 0.5
    center = max(center, 0.013)    # 方块中心至少离左边界 0.013, 避免被裁
    fig.text(center, ty, letter, transform=fig.transFigure,
             ha="center", va="center", fontsize=size, fontweight="bold",
             color="white", zorder=31,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY,
                       edgecolor="none", linewidth=0))


def load_country_geoms():
    from cartopy.io import shapereader
    reader = shapereader.Reader(SHP_PATH)
    out = []
    for rec in reader.records():
        geom = rec.geometry
        if geom is None:
            continue
        out.append({"iso3": str(rec.attributes.get("ISO_A3", "")).strip(),
                    "name": str(rec.attributes.get("NAME", "")).strip(),
                    "geom": geom})
    return out


def draw_country_map(ax, value_by_iso3, norm, cmap, cbar_label, cbar_fs=9, tick_fs=8):
    import cartopy.crs as ccrs
    records = load_country_geoms()
    for rec in records:
        iso3 = rec["iso3"]
        if iso3 in value_by_iso3 and np.isfinite(value_by_iso3[iso3]):
            color = cmap(norm(value_by_iso3[iso3]))
        else:
            color = MISSING_COLOR
        try:
            ax.add_geometries([rec["geom"]], crs=ccrs.PlateCarree(),
                              facecolor=color, edgecolor="0.4", linewidth=0.2)
        except Exception as exc:  # noqa: BLE001
            continue
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, orientation="horizontal", pad=0.03,
                      fraction=0.045, aspect=30)
    cb.set_label(cbar_label, fontsize=cbar_fs, color=BLACK)
    cb.ax.tick_params(labelsize=tick_fs)


# =========================================================================== #
# Panel A — 数据链流程图
# =========================================================================== #
def _arrow(ax, p_start, p_end):
    a = FancyArrowPatch(p_start, p_end, arrowstyle="-|>", mutation_scale=14,
                        linewidth=1.1, color=BLACK, zorder=1)
    ax.add_patch(a)


def _card(ax, x, y, w, h, title, body, fc, ec, fs_title=9.2, fs_body=8.0, gap=0.80):
    """圆角卡片: 首行加粗标题 + 若干行正文 (fc 填充 / ec 边框)。"""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.012,rounding_size=0.05",
                 linewidth=1.1, edgecolor=ec, facecolor=fc, zorder=2))
    lines = len(title) + len(body)
    yy = y + h / 2 + (lines - 1) * gap / 2
    for t in title:
        ax.text(x + w / 2, yy, t, ha="center", va="center", fontsize=fs_title,
                fontweight="bold", color=ec, zorder=3)
        yy -= gap
    for b in body:
        ax.text(x + w / 2, yy, b, ha="center", va="center", fontsize=fs_body,
                color=BLACK, zorder=3)
        yy -= gap


def panel_a(ax):
    # 参考图复刻: 深蓝徽章 "a" + 标题 + 4 列流程卡片
    #   蓝色 = 数据准备 (列1-2), 粉色 = 因果/ML 分析 (列3-4)
    BLUE_FC = "#DCE6F1"; BLUE_EC = NAVY
    PINK_FC = "#FBE9EC"; PINK_EC = "#C0504D"
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.55, 10.40)
    ax.axis("off")

    W = 2.22
    XS = [0.08, 2.62, 5.16, 7.70]

    # ---- 标题 "a" 由 panel_badge 统一在轴外绘制, 这里只画标题 ----
    #     题目左起点与 b/d/f 面板的 set_title(loc="left") 对齐: 都从轴左缘开始
    ax.text(0.0, 10.25, "Data pipeline and modelling chain", ha="left", va="center",
            fontsize=16.5, fontweight="bold", color=BLACK, zorder=3)

    # ---- 主框 (横向流程, 顶边对齐, 箭头在中心) ----
    ym, hm = 6.00, 3.20
    _card(ax, XS[0], ym, W, hm, ["PAH emission inventories"],
          ["(CEDS v3.1, 1980–2021)", "Non-methyl 30 · Methyl 10 · All 40"],
          BLUE_FC, BLUE_EC)
    _card(ax, XS[1], ym, W, hm, ["Gridded emissions"],
          ["→ population-weighted", "intensity (BaP-eq)"], BLUE_FC, BLUE_EC)
    _card(ax, XS[2], ym, W, hm, ["Country × year × sex panel"],
          ["(2000–2021)"], PINK_FC, PINK_EC)
    _card(ax, XS[3], ym, W, hm, ["Outcome: thyroid cancer"],
          ["ASIR (log-asir)"], PINK_FC, PINK_EC)

    # ---- 子框 第一层 (直接挂在主框下方, 行缝为 0) ----
    ys1, hs1 = 2.80, 3.20
    _card(ax, XS[0], ys1, W, hs1, ["Covariates"],
          ["GDP · Urbanization", "· PM$_{2.5}$ · UHC · Overweight"], BLUE_FC, BLUE_EC)
    _card(ax, XS[1], ys1, W, hs1, ["Lag 10–15 exposure"],
          ["log$_2$(PAH) / per capita", "· all 40"], BLUE_FC, BLUE_EC)
    _card(ax, XS[2], ys1, W, hs1, ["Two-way fixed effects"],
          ["+ robust SE", "+ RCS (per sex)"], PINK_FC, PINK_EC)
    _card(ax, XS[3], ys1, W, hs1, ["Predictive ML models"],
          ["(MLP + 4 benchmarks)", "· SHAP · ALE"], PINK_FC, PINK_EC)

    # ---- 子框 第二层 (仅列 3-4, 分析类, 行缝为 0) ----
    ys2, hs2 = -0.40, 3.20
    _card(ax, XS[2], ys2, W, hs2, ["Sensitivity analyses"],
          ["(panel D)"], PINK_FC, PINK_EC)
    _card(ax, XS[3], ys2, W, hs2, ["Predictive rank,"],
          ["nature of non-linearity", "(panel B/C)"], PINK_FC, PINK_EC)

    # ---- 横向流程箭头 (主框行中点) ----
    y_arrow = ym + hm / 2
    for i in range(3):
        _arrow(ax, (XS[i] + W, y_arrow), (XS[i + 1], y_arrow))

    # ---- 纵向父子连接线 (行缝为 0 时自动跳过) ----
    def vline(x, y0, y1, c, lw=1.0):
        if y1 <= y0:
            return
        ax.plot([x, x], [y0, y1], color=c, lw=lw, zorder=1)
    for i in range(4):
        vline(XS[i] + W / 2, ys1 + hs1, ym, BLUE_EC if i < 2 else PINK_EC)
    for i in (2, 3):
        vline(XS[i] + W / 2, ys2 + hs2, ys1, PINK_EC)


# =========================================================================== #
# Panel B / C — 世界地图
# =========================================================================== #
def build_maps():
    exp = pd.read_csv(os.path.join(SRC, "mf1_panelB_pah_map_all_pah_40.csv"))
    exp_map = dict(zip(exp["iso3"], exp["raw_value"]))
    asir = pd.read_csv(os.path.join(SRC, "mf1_panelC_asir_map_female.csv"))
    asir_map = dict(zip(asir["iso3"], asir["asir"]))
    return exp_map, asir_map


def panel_b(ax, exp_map):
    ax.set_title("Population-weighted BaP-eq exposure (All 40 PAHs)",
                 fontsize=11.5, fontweight="bold", color=BLACK, pad=6, loc="left")
    vals = np.array(list(exp_map.values()), dtype=float)
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0] if np.any(vals > 0) else vals
    norm = LogNorm(vmin=float(np.min(vals)), vmax=float(np.max(vals)))
    draw_country_map(ax, exp_map, norm, plt.get_cmap(CMAP_MAP),
                     "BaP-eq (log scale), lag window 2006–2011", cbar_fs=11, tick_fs=9)


def panel_c(ax, asir_map):
    ax.set_title("Thyroid cancer ASIR (2021, female)",
                 fontsize=11.5, fontweight="bold", color=BLACK, pad=6, loc="left")
    vals = np.array(list(asir_map.values()), dtype=float)
    vals = vals[np.isfinite(vals)]
    norm = Normalize(vmin=float(np.min(vals)), vmax=float(np.max(vals)))
    draw_country_map(ax, asir_map, norm, plt.get_cmap(CMAP_MAP),
                     "ASIR per 100,000 (2021)", cbar_fs=11, tick_fs=9)


# =========================================================================== #
# Panel D — 模型泛化 R²
# =========================================================================== #
def panel_d(ax):
    ax.set_title("Model generalisation (R²)", fontsize=11.5, fontweight="bold",
                 color=BLACK, pad=8, loc="left")
    perf = pd.read_csv(os.path.join(SRC, "mf2_panelA_model_performance.csv"))
    mask = perf["metric"] == "r2"
    piv = perf[mask].pivot_table(index="model", columns="validation_scheme",
                                 values="value").reset_index()
    models = ["ElasticNet", "RandomForest", "XGBoost", "LightGBM", "MLP"]
    models = [m for m in models if m in piv["model"].tolist()]
    piv = piv.set_index("model").reindex(models)
    x = np.arange(len(models))
    width = 0.36
    palette = ["#4c72b0", "#dd8452"]
    for i, (scheme, label) in enumerate([("cv", "Group CV"), ("time", "Time holdout")]):
        vals = piv[scheme].values
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=label, color=palette[i])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8.0, color=BLACK)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, color=BLACK, rotation=18, ha="right")
    ax.set_ylabel("R²", fontsize=12, color=BLACK)
    ax.set_ylim(0, max(piv["cv"].max(), piv["time"].max()) * 1.22)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)


# =========================================================================== #
# Panel E — SHAP beeswarm
# =========================================================================== #
def panel_e(ax):
    ax.set_title("SHAP beeswarm (best model: MLP)", fontsize=11, fontweight="bold",
                 color=BLACK, pad=8, loc="left")
    df = pd.read_csv(os.path.join(SRC, "mf2_panelB_shap_beeswarm.csv"),
                     encoding="utf-8-sig")
    imp = df.groupby("feature")["shap_value"].apply(lambda s: s.abs().mean())
    order = imp.sort_values(ascending=False).index.tolist()
    n = len(order)
    positions = np.arange(n)[::-1]
    rng = np.random.RandomState(cfg.SEED)
    cmap = plt.get_cmap("RdBu_r")
    all_shap = df["shap_value"].values.astype(float)
    xmin, xmax = float(np.min(all_shap)), float(np.max(all_shap))
    pad = 0.10 * (xmax - xmin)

    for pos, feat in zip(positions, order):
        sub = df[df["feature"] == feat]
        sh = sub["shap_value"].values.astype(float)
        fv = sub["feature_value"].values.astype(float)
        vmin, vmax = float(np.nanmin(fv)), float(np.nanmax(fv))
        if not np.isfinite(vmin) or vmin == vmax:
            vmin, vmax = vmin - 1.0, vmax + 1.0
        cnorm = Normalize(vmin, vmax)
        colors = cmap(cnorm(fv))
        jitter = rng.uniform(-0.28, 0.28, size=len(sh))
        ax.scatter(sh, pos + jitter, c=colors, s=9, alpha=0.72,
                   linewidths=0, edgecolors="none", rasterized=True)
        ax.text(xmax + pad * 0.3, pos, f"mean|SHAP| = {imp[feat]:.3f}",
                fontsize=7.5, va="center", ha="left", color=BLACK)

    ax.set_yticks(positions)
    ax.set_yticklabels(order, fontsize=10.5, color=BLACK)
    ax.axvline(0, color="grey", lw=0.9, ls=":")
    ax.set_xlim(xmin - pad * 0.25, xmax + pad * 5.8)
    ax.set_ylim(-0.7, n + 0.55)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("SHAP value (contribution to log-ASIR prediction)",
                  fontsize=11.5, color=BLACK)
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)

    sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, pad=0.01, fraction=0.03, aspect=26)
    cb.set_label("Feature value (low → high, scaled per feature)", fontsize=9.5, color=BLACK)
    cb.ax.tick_params(labelsize=8.5)


# =========================================================================== #
# Panel F — 暴露-反应 RCS (只保留 all-40, 女/男两个子图)
# =========================================================================== #
def panel_f(fig, rect):
    inner = fig.add_gridspec(2, 1, left=rect[0], bottom=rect[1],
                             right=rect[0] + rect[2], top=rect[1] + rect[3],
                             hspace=0.16)
    ax_f = fig.add_subplot(inner[0])
    ax_m = fig.add_subplot(inner[1], sharex=ax_f)
    df = pd.read_csv(os.path.join(SRC, "mf2_panelC_dose_response.csv"),
                     encoding="utf-8-sig")
    sub = df[df["caliber"] == "log2_all40"]
    colors = {"female": "#d62728", "male": "#1f77b4"}
    sex_labels = {"female": "Female", "male": "Male"}
    sex_axes = [("female", ax_f), ("male", ax_m)]
    for i, (sex, ax) in enumerate(sex_axes):
        d = sub[sub["sex"] == sex].sort_values("exposure_grid")
        x_ref = float(d["reference"].iloc[0])
        ax.fill_between(d["exposure_grid"], d["lower95"], d["upper95"],
                        color=colors[sex], alpha=0.18, label="95% CI")
        ax.plot(d["exposure_grid"], d["estimate"], color=colors[sex], lw=2.4,
                label=f"{sex_labels[sex]} (RCS)")
        ax.axhline(0.0, color="grey", lw=1.0, ls="--")
        ax.axvline(x_ref, color=BLACK, lw=0.8, ls=":", alpha=0.6)
        ax.grid(True, ls="--", alpha=0.32)
        ax.tick_params(labelsize=10.5)
        po, pn = RCS_P[sex]
        ax.set_ylabel(f"{sex_labels[sex]}\nlog(ASIR)", fontsize=11.5, color=BLACK)
        ax.text(0.97, 0.95, f"$P_{{\\mathrm{{overall}}}}$ < {po:.1e}\n"
                           f"$P_{{\\mathrm{{nonlinear}}}}$ = {pn:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=BLACK)
        if i == 0:
            ax.set_title("Exposure–response association (RCS, lag 10–15)",
                         fontsize=11.5, fontweight="bold", color=BLACK, pad=8,
                         loc="left")
        ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax_m.set_xlabel("log2(BaP-eq, lag 10–15)", fontsize=12, color=BLACK)
    # 统一 x / y 范围
    ymax = max(ax_f.get_ylim()[1], ax_m.get_ylim()[1])
    ymin = min(ax_f.get_ylim()[0], ax_m.get_ylim()[0])
    ax_f.set_ylim(ymin, ymax)
    ax_m.set_ylim(ymin, ymax)
    xmin = min(ax_f.get_xlim()[0], ax_m.get_xlim()[0])
    xmax = max(ax_f.get_xlim()[1], ax_m.get_xlim()[1])
    ax_f.set_xlim(xmin, xmax)
    ax_m.set_xlim(xmin, xmax)
    return ax_f


# =========================================================================== #
# Panel G — 敏感性森林图
# =========================================================================== #
SEN_VARIANT_LABEL = {
    "lag0_5": "Lag 0–5", "lag5_10": "Lag 5–10", "lag10_15": "Lag 10–15 (main)",
    "lag15_20": "Lag 15–20", "female": "Sex: female", "male": "Sex: male",
    "asmr": "Outcome: ASMR", "daly_rate": "Outcome: DALY",
    "log2_pah (BaP_eq)": "Exposure: BaP-eq", "log2_bap_only ( BaP)": "Exposure: BaP-only",
    "exclude_small": "Excl. small",
    "drop_high_screening": "Excl. high screen.", "uhc_low_uhc": "UHC low",
    "uhc_high_uhc": "UHC high", "complete_case": "Complete case",
    "available_case_crude": "Avail. case", "winsorize": "Winsorize",
    "country_fe_year_linear": "FE + yr trend",
    "exclude_unreliable_exposure": "Excl. unreliable",
    "drop_Africa": "− Africa", "drop_Asia": "− Asia", "drop_Europe": "− Europe",
    "drop_NorthAmerica": "− N.Am.", "drop_Oceania": "− Oceania",
    "drop_SouthAmerica": "− S.Am.", "drop_Other": "− Other",
}


def sens_label(row):
    # label 形如 "SEN-13  exclude_unreliable_exposure  [female]"，提取中间的 variant
    v = str(row["label"])
    m = re.match(r"^SEN-\d+\s+(.*?)\s*\[(?:female|male)\]\s*$", v)
    variant = m.group(1).strip() if m else v.strip()
    return SEN_VARIANT_LABEL.get(variant, variant)


def panel_g(ax):
    ax.set_title("Sensitivity analysis (two-way fixed effects model)",
                 fontsize=11, fontweight="bold", color=BLACK, pad=8, loc="left")
    fp = pd.read_csv(os.path.join(SRC, "mf2_panelD_sensitivity_forest.csv"))
    done = fp[fp["status"] == "done"].copy()
    done["lbl"] = done.apply(sens_label, axis=1)
    # 按 label 分组, 每行一个 variant, 同一行叠加 female(红) 与 male(蓝) 两点
    grouped = []
    for lbl, grp in done.groupby("lbl", sort=False):
        grp = grp.drop_duplicates(subset="sex", keep="first")
        order = ["female", "male"]
        grp = grp.set_index("sex").reindex(order).dropna(subset=["estimate"])
        grouped.append((lbl, grp))
    grouped = grouped[::-1]
    y = np.arange(len(grouped))

    ax.axvline(0, color="grey", lw=1.1, ls="--", zorder=0)
    sex_color = {"female": "#d62728", "male": "#1f77b4"}
    for yi, (lbl, grp) in zip(y, grouped):
        for sex, (_, r) in zip(grp.index, grp.iterrows()):
            color = sex_color[sex]
            ax.plot([r["lower95"], r["upper95"]], [yi, yi], color=color, lw=1.8, zorder=1)
            ax.plot(r["estimate"], yi, "o", color=color, ms=4.8,
                    mec="white", mew=0.5, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for lbl, _ in grouped], fontsize=7, color=BLACK)
    ax.set_ylim(-1.0, len(grouped) + 0.60)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("β (log2-PAH → log ASIR)", fontsize=11, color=BLACK)
    xmin = float(fp["lower95"].min())
    xmax = float(fp["upper95"].max())
    pad = 0.06 * (xmax - xmin)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    handles = [plt.Line2D([0], [0], color="#d62728", marker="o", lw=1.8,
                          label="Female"),
               plt.Line2D([0], [0], color="#1f77b4", marker="o", lw=1.8,
                          label="Male")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              fontsize=9.5, frameon=False, ncol=2)


# =========================================================================== #
# 渲染一版
# =========================================================================== #
def _apply_style(font_family, font_list):
    matplotlib.rcParams["font.family"] = font_family
    matplotlib.rcParams["font.sans-serif"] = font_list
    matplotlib.rcParams["font.serif"] = font_list
    matplotlib.rcParams["font.size"] = 10
    # 让数学文本 (下标等) 的字体与正文一致
    if font_family == "sans-serif":
        matplotlib.rcParams["mathtext.fontset"] = "custom"
        matplotlib.rcParams["mathtext.rm"] = "sans"
        matplotlib.rcParams["mathtext.it"] = "sans:italic"
        matplotlib.rcParams["mathtext.bf"] = "sans:bold"
    else:
        matplotlib.rcParams["mathtext.fontset"] = "custom"
        matplotlib.rcParams["mathtext.rm"] = "serif"
        matplotlib.rcParams["mathtext.it"] = "serif:italic"
        matplotlib.rcParams["mathtext.bf"] = "serif:bold"
    matplotlib.rcParams["axes.labelcolor"] = BLACK
    matplotlib.rcParams["xtick.color"] = BLACK
    matplotlib.rcParams["ytick.color"] = BLACK
    matplotlib.rcParams["text.color"] = BLACK
    matplotlib.rcParams["axes.edgecolor"] = BLACK


# 每个单图面板的 (figsize, axes rect)。rect 为 figure 坐标 [left, bottom, w, h],
# 留出左侧与顶部空间放角标; 各面板按自身内容比例取合适的长宽比。
SINGLE_CFG = {
    "a": {"size": (9.0, 2.9), "rect": [0.050, 0.035, 0.905, 0.900]},
    "b": {"size": (7.0, 4.2), "rect": [0.075, 0.055, 0.870, 0.800]},
    "c": {"size": (7.0, 4.2), "rect": [0.075, 0.055, 0.870, 0.800]},
    "d": {"size": (6.8, 4.4), "rect": [0.095, 0.080, 0.860, 0.800]},
    "e": {"size": (7.4, 4.6), "rect": [0.095, 0.075, 0.860, 0.800]},
    "f": {"size": (6.8, 6.2), "rect": [0.120, 0.060, 0.820, 0.870]},
    "g": {"size": (7.2, 6.4), "rect": [0.170, 0.060, 0.775, 0.870]},
}


def render_single(font_family, font_list, tag, prefix):
    """单独导出某面板 (a–g) 为 PNG/PDF, 样式与主图完全一致。"""
    _apply_style(font_family, font_list)
    import cartopy.crs as ccrs
    proj = ccrs.Robinson(central_longitude=0)
    exp_map, asir_map = build_maps()

    cfg = SINGLE_CFG[tag]
    fig = plt.figure(figsize=cfg["size"], dpi=DPI)
    rect = cfg["rect"]
    top = rect[1] + rect[3]

    if tag == "a":
        ax = fig.add_axes(rect)
        panel_a(ax)
    elif tag == "b":
        ax = fig.add_axes(rect, projection=proj)
        ax.set_aspect("auto")
        panel_b(ax, exp_map)
    elif tag == "c":
        ax = fig.add_axes(rect, projection=proj)
        ax.set_aspect("auto")
        panel_c(ax, asir_map)
    elif tag == "d":
        ax = fig.add_axes(rect)
        panel_d(ax)
    elif tag == "e":
        ax = fig.add_axes(rect)
        panel_e(ax)
    elif tag == "f":
        ax = panel_f(fig, rect)
    elif tag == "g":
        ax = fig.add_axes(rect)
        panel_g(ax)
    else:
        raise ValueError(tag)

    fig.canvas.draw()
    panel_badge(fig, ax, tag, top=top)
    out = os.path.join(FIG_DIR, f"{prefix}_{tag}")
    fig.savefig(out + ".png", dpi=DPI, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".tiff", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved single panel {tag}: {out}.png / .pdf / .tiff")


def render(font_family, font_list, out_name):
    _apply_style(font_family, font_list)

    import cartopy.crs as ccrs
    proj = ccrs.Robinson(central_longitude=0)
    exp_map, asir_map = build_maps()

    fig = plt.figure(figsize=A4, dpi=DPI)
    # 纵向区间 (figure 坐标: bottom→top)。保持 a 的空间不动, b/c 上移贴近 a 底部,
    # d/e 与 f/g 逐行拉开间距、更舒展。
    A_BOT, A_TOP = 0.7818, 0.9800
    BC_BOT, BC_TOP = 0.6020, 0.7350
    DE_BOT, DE_TOP = 0.3750, 0.5400
    FG_BOT, FG_TOP = 0.0350, 0.3140
    LFT, CW, RW = 0.050, 0.370, 0.605

    # A 整行
    ax_a = fig.add_axes([LFT, A_BOT, 0.925, A_TOP - A_BOT])
    panel_a(ax_a)

    # B | C (地图)
    ax_b = fig.add_axes([LFT, BC_BOT, CW, BC_TOP - BC_BOT], projection=proj)
    ax_b.set_aspect("auto")
    panel_b(ax_b, exp_map)
    ax_c = fig.add_axes([RW, BC_BOT, CW, BC_TOP - BC_BOT], projection=proj)
    ax_c.set_aspect("auto")
    panel_c(ax_c, asir_map)

    # D | E
    ax_d = fig.add_axes([LFT, DE_BOT, CW, DE_TOP - DE_BOT])
    panel_d(ax_d)
    ax_e = fig.add_axes([RW, DE_BOT, CW, DE_TOP - DE_BOT])
    panel_e(ax_e)

    # F | G  (F 为 2 个子图)
    ax_f = panel_f(fig, (LFT, FG_BOT, CW, FG_TOP - FG_BOT))
    ax_g = fig.add_axes([RW, FG_BOT, CW, FG_TOP - FG_BOT])
    panel_g(ax_g)

    # 先绘制一次, 使各 axes 位置确定后, 再把面板徽章统一放到图片外侧 (白底蓝框)
    fig.canvas.draw()
    for axis, letter, top in [(ax_a, "a", A_TOP), (ax_b, "b", BC_TOP),
                              (ax_c, "c", BC_TOP), (ax_d, "d", DE_TOP),
                              (ax_e, "e", DE_TOP), (ax_f, "f", FG_TOP),
                              (ax_g, "g", FG_TOP)]:
        panel_badge(fig, axis, letter, top=top)

    fig.savefig(os.path.join(FIG_DIR, out_name + ".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, out_name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, out_name + ".svg"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, out_name + ".tiff"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_name}.png / .pdf / .svg / .tiff")


def main():
    ensure_dirs()
    for tag, fam, flist, out in FONT_VERSIONS:
        print(f"\n=== {tag} ===")
        render(fam, flist, out)
        # 每个面板单独输出: <out>_a/png · _b/png ... _g/png + 对应 pdf
        for letter in "abcdefg":
            render_single(fam, flist, letter, out)
    print("\nDONE. Two font versions saved to", FIG_DIR)


if __name__ == "__main__":
    main()
