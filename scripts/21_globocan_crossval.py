"""
21_globocan_crossval.py — SEN-11 GLOBOCAN 甲状腺癌 ASR 与 GBD ASIR 交叉验证

目的: 用独立数据源 (IARC GLOBOCAN 2022) 的甲状腺癌年龄标化发病率 (ASR World),
      与本研究使用的 IHME GBD 2023 甲状腺癌 ASIR 做横断面一致性检验,
      验证 GBD 结局数据的可靠性 (SEN-11)。

输入:
  dataset-asr-inc-males-in-2024-thyroid.csv    GLOBOCAN 甲状腺癌 男性 ASR (World)
  dataset-asr-inc-females-in-2024-thyroid.csv  GLOBOCAN 甲状腺癌 女性 ASR (World)
  output/asir_country.csv                      GBD 甲状腺癌 ASIR (取最近年份)

输出:
  output/tables/globocan_cross_validation.csv  相关系数 + 一致性指标
  output/figures/Figure7_globocan_vs_gbd.png   散点图 (对角一致性)
"""
import os
import importlib.util

import numpy as np
import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

BASE = cfg.BASE_DIR
GLOBOCAN = {
    "male":   os.path.join(BASE, "dataset-asr-inc-males-in-2024-thyroid.csv"),
    "female": os.path.join(BASE, "dataset-asr-inc-females-in-2024-thyroid.csv"),
}


def _read_globocan(path, sex):
    df = pd.read_csv(path)
    iso3_col = next(c for c in df.columns if "Alpha" in c)
    asr_col = next(c for c in df.columns if "ASR" in c)
    out = pd.DataFrame({
        "iso3": df[iso3_col].astype(str).str.strip(),
        "sex": sex,
        "globocan_asr": pd.to_numeric(df[asr_col], errors="coerce"),
    })
    # 仅保留 3 字母 ISO3 国家 (排除任何区域汇总)
    out = out[out["iso3"].str.match(r"^[A-Z]{3}$", na=False)]
    return out.dropna(subset=["globocan_asr"])


def _spearman_pearson(x, y):
    from scipy.stats import spearmanr, pearsonr
    ok = pd.notna(x) & pd.notna(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return np.nan, np.nan, np.nan, np.nan, int(len(x))
    rho, p_s = spearmanr(x, y)
    r, p_p = pearsonr(x, y)
    return rho, p_s, r, p_p, int(len(x))


def main():
    cfg.ensure_dirs()

    asir = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "asir_country.csv"))
    recent_year = int(asir["year"].max())
    asir_recent = asir[asir["year"] == recent_year][["iso3", "sex", "asir"]].copy()
    print(f"GBD ASIR 参考年: {recent_year}  ({len(asir_recent)} 行)")

    g_parts = []
    for sex, path in GLOBOCAN.items():
        if not os.path.isfile(path):
            print(f"[WARN] 缺少 GLOBOCAN 文件: {path}")
            continue
        g_parts.append(_read_globocan(path, sex))
        print(f"  GLOBOCAN {sex}: {len(g_parts[-1])} 国")
    if not g_parts:
        raise SystemExit("无 GLOBOCAN 数据")
    globo = pd.concat(g_parts, ignore_index=True)

    merged = globo.merge(asir_recent, on=["iso3", "sex"], how="inner")
    print(f"合并后样本: {len(merged)} 行, {merged['iso3'].nunique()} 国")

    rows = []
    for sex in ("male", "female", "both"):
        if sex == "both":
            sub = merged
        else:
            sub = merged[merged["sex"] == sex]
        rho, p_s, r, p_p, n = _spearman_pearson(sub["globocan_asr"], sub["asir"])
        rows.append({
            "comparison": f"GLOBOCAN 2022 ASR vs GBD {recent_year} ASIR ({sex})",
            "n_countries": n,
            "spearman_rho": rho,
            "spearman_p": p_s,
            "pearson_r": r,
            "pearson_p": p_p,
            "mean_globocan_asr": sub["globocan_asr"].mean() if len(sub) else np.nan,
            "mean_gbd_asir": sub["asir"].mean() if len(sub) else np.nan,
        })

    out = pd.DataFrame(rows)
    out_path = os.path.join(cfg.TABLE_DIR, "globocan_cross_validation.csv")
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    pd.set_option("display.width", 160)
    print(out.round(4).to_string(index=False))

    # ---- 散点图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        colors = {"male": "#1f77b4", "female": "#d62728"}
        for sex in ("male", "female"):
            sub = merged[merged["sex"] == sex]
            rho, p_s, _, _, _ = _spearman_pearson(sub["globocan_asr"], sub["asir"])
            ax.scatter(sub["globocan_asr"], sub["asir"], s=22, alpha=0.7,
                       c=colors[sex], label=f"{sex} (ρ={rho:.3f}, p={p_s:.2g})")
        lim = [0, max(merged["globocan_asr"].max(), merged["asir"].max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1, alpha=0.5, label="y=x")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("GLOBOCAN 2022 甲状腺癌 ASR (World), 每10万")
        ax.set_ylabel(f"GBD {recent_year} 甲状腺癌 ASIR, 每10万")
        ax.set_title("SEN-11 GLOBOCAN 交叉验证: 独立数据源 ASR 一致性")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig_path = os.path.join(cfg.FIG_DIR, "Figure7_globocan_vs_gbd.png")
        fig.savefig(fig_path, dpi=150)
        print(f"Saved: {fig_path}")
    except Exception as e:
        print(f"[WARN] 散点图绘制失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
