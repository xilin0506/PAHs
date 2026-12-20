"""
25_gems_exposure_split.py — 将 GEMS 40 种 PAH 拆为三套「TEF 加权」暴露

背景:
  三套并列暴露, 全部按毒性当量(TEF)加权 (甲基借用母体 TEF, 见 §6.1):
    (1) 非甲基 30 种 PAH: 按 TEF 加权 -> BaP_eq (主暴露, 覆盖 country_exposure_gems.csv)
    (2) 甲基 10 种 PAH:   按母体 TEF 加权 -> BaP_eq (并列第二暴露, country_exposure_methyl.csv)
    (3) 40 种全 PAH 加权:  非甲基 TEF + 甲基母体 TEF -> BaP_eq (第三套集合暴露, country_exposure_all40.csv)

输入:
  output/gems/country_exposure_gems_compound.csv  (单化合物长表, 40 种)
  GEMS_31种PAHs_BaP加权参数_甲状腺癌研究.xlsx    (40 种英文名 + TEF)
输出:
  output/gems/country_exposure_gems.csv          (非甲基 30 种 BaP_eq: 列 bap_eq_gems)
  output/gems/country_exposure_methyl.csv        (甲基 10 种 BaP_eq: 列 bap_eq_methyl)
  output/gems/country_exposure_all40.csv         (40 种全 BaP_eq: 列 bap_eq_all40)
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP_PATH = os.path.join(BASE_DIR, "output", "gems", "country_exposure_gems_compound.csv")
XLSX_PATH = os.path.join(BASE_DIR, "GEMS_31种PAHs_BaP加权参数_甲状腺癌研究.xlsx")
OUT_BAEQ = os.path.join(BASE_DIR, "output", "gems", "country_exposure_gems.csv")
OUT_METHYL = os.path.join(BASE_DIR, "output", "gems", "country_exposure_methyl.csv")
OUT_ALL40 = os.path.join(BASE_DIR, "output", "gems", "country_exposure_all40.csv")


def main():
    comp = pd.read_csv(COMP_PATH)
    w = pd.read_excel(XLSX_PATH)

    en_col = [c for c in w.columns if "英文" in str(c)][0]
    tef_col = [c for c in w.columns if "权重" in str(c)][0]
    tef = dict(zip(w[en_col], w[tef_col].astype(float)))
    methyl_names = set(w[w[en_col].str.contains("Methyl", case=False)][en_col])

    comp_names = set(comp["compound"])
    missing = comp_names - set(tef)
    if missing:
        raise SystemExit(f"compound 长表存在权重表缺失的化合物: {missing}")
    print(f"[check] 权重表化合物数={len(tef)}, 甲基={len(methyl_names)}, "
          f"非甲基={len(tef) - len(methyl_names)}")
    print(f"[check] 甲基清单: {sorted(methyl_names)}")

    # (1) 非甲基 BaP_eq
    nm = comp[~comp["compound"].isin(methyl_names)].copy()
    nm["w"] = nm["compound"].map(tef) * nm["emission"]
    bap_eq = (nm.groupby(["iso3", "year"], as_index=False)["w"].sum()
               .rename(columns={"w": "bap_eq_gems"}))
    bap_eq.to_csv(OUT_BAEQ, index=False)
    print(f"[out] 非甲基 BaP_eq: {bap_eq.shape}, 国家={bap_eq['iso3'].nunique()}")

    # (2) 甲基 TEF 加权 BaP_eq: 10 种甲基按母体 TEF 加权 (与全40口径一致, 见 §6.1)
    meth = comp[comp["compound"].isin(methyl_names)].copy()
    meth["w"] = meth["compound"].map(tef) * meth["emission"]
    bap_eq_methyl = (meth.groupby(["iso3", "year"], as_index=False)["w"].sum()
                      .rename(columns={"w": "bap_eq_methyl"}))
    bap_eq_methyl.to_csv(OUT_METHYL, index=False)
    print(f"[out] 甲基 TEF 加权 BaP_eq: {bap_eq_methyl.shape}, "
          f"国家={bap_eq_methyl['iso3'].nunique()}")
    print(f"[info] 甲基 BaP_eq min={bap_eq_methyl['bap_eq_methyl'].min():.4g}, "
          f"median={bap_eq_methyl['bap_eq_methyl'].median():.4g}, "
          f"max={bap_eq_methyl['bap_eq_methyl'].max():.4g}")

    # (3) 40 种全 PAH 加权 BaP_eq: 非甲基 TEF + 甲基(母体 TEF) —— 第三套集合暴露
    all40 = comp.copy()
    all40["w"] = all40["compound"].map(tef) * all40["emission"]
    bap_eq_all40 = (all40.groupby(["iso3", "year"], as_index=False)["w"].sum()
                     .rename(columns={"w": "bap_eq_all40"}))
    bap_eq_all40.to_csv(OUT_ALL40, index=False)
    print(f"[out] 40 种全 BaP_eq: {bap_eq_all40.shape}, 国家={bap_eq_all40['iso3'].nunique()}")
    print(f"[info] 40 种全 BaP_eq min={bap_eq_all40['bap_eq_all40'].min():.4g}, "
          f"median={bap_eq_all40['bap_eq_all40'].median():.4g}, "
          f"max={bap_eq_all40['bap_eq_all40'].max():.4g}")


if __name__ == "__main__":
    main()
