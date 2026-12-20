"""
30_clbr_crosssection.py — Cl/Br-PAH 2018 空间横截面分析

数据出处（确证）:
  Yueyao Yang et al., 2025 — global Cl/Br-PAH 工业源排放清单
  Notes 明确: "the calculated emissions ... for each country in 2018"
  因此排放清单基准年份 = 2018, 与 2018 ASIR 及 2018 协变量构成有效横截面。

输入 xlsx (只读, 不修改):
  全球各个国家地区CIBrPAHs排放量\
    Figure 4.xlsx  Figure 4a_ClBr-PAH emissions : Country(Area) -> Cl/Br-PAH emissions (kg)   [184 国]
                   Figure 4c                   : NAME -> Cl/Br-PAHS (g/cap)                  [182 国]
    Figure 3.xlsx  Figure 3a_* (stack gas) + Figure 3b_* (i-PM): Name -> ClPAHs(g)/BrPAHs(g)

输出:
  output/clbr_emissions_country.csv   国家级排放 + ISO3 (供下游合并)
"""
import os
import re
import importlib.util
from functools import lru_cache

import numpy as np
import pandas as pd

_BASE = os.path.dirname(os.path.abspath(__file__))
_cfg_path = os.path.join(_BASE, "00_config.py")
_spec = importlib.util.spec_from_file_location("_cfg", _cfg_path)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

CLBR_DIR = os.path.join(cfg.BASE_DIR, "全球各个国家地区CIBrPAHs排放量")
OUT = cfg.OUTPUT_DIR

# ---- 归一化: 大写 + 去空格/标点, 用于匹配与连接 ----
_REMOVE = re.compile(r"[^A-Z0-9]+")


def norm(name: str) -> str:
    """规范化国家名用于匹配/连接: 大写, 去除所有非字母数字。"""
    if not isinstance(name, str):
        return ""
    return _REMOVE.sub("", name.upper())


# ---- 国家别名: <规范化名> -> ISO3 (优先于 pycountry, 用于顺序/拼写差异) ----
NAME_OVERRIDES = {
    "USA": "USA", "UNITEDSTATES": "USA", "UNITEDSTATESOFAMERICA": "USA",
    "UK": "GBR", "UNITEDKINGDOM": "GBR", "BRITAIN": "GBR", "GREATBRITAIN": "GBR",
    "ENGLAND": "GBR", "SCOTLAND": "GBR", "WALES": "GBR",
    "RUSSIA": "RUS", "RUSSIANFEDERATION": "RUS",
    "IRAN": "IRN", "SOUTHKOREA": "KOR", "KOREA": "KOR", "KOREAREPUBLICOF": "KOR",
    "VIETNAM": "VNM", "VIETNAM": "VNM", "VIETNAM": "VNM",
    "SYRIA": "SYR",
    "LAOS": "LAO",
    "BOLIVIA": "BOL", "VENEZUELA": "VEN",
    "TANZANIA": "TZA",
    "BRUNEI": "BRN", "CAPEVERDE": "CPV", "CABOVERDE": "CPV",
    "CONGOTHEDEMOCRATICREPUBLICOF": "COD", "DEMOCRATICREPUBLICOFCONGO": "COD",
    "DRCONGO": "COD",
    "CONGOTHEREPUBLICOFTHE": "COG", "REPUBLICOFTHECONGO": "COG",
    "IVORYCOAST": "CIV", "COTEDIVOIRE": "CIV",
    "EASTTIMOR": "TLS", "TIMORLESTE": "TLS",
    "SWAZILAND": "SWZ", "ESWATINI": "SWZ",
    "MACEDONIATHEFORMERYUGOSLAVREPUBLICOF": "MKD", "NORTHMACEDONIA": "MKD",
    "MACEDONIA": "MKD",
    "CZECHREPUBLIC": "CZE", "CZECHIA": "CZE",
    "TURKEY": "TUR", "TURKIYE": "TUR",
    "MOLDOVA": "MDA", "REPUBLICOFMOLDOVA": "MDA",
    "PALESTINE": "PSE", "STATEOF PALESTINE": "PSE",
    "WESTBANKANDGAZA": "PSE",
    "KOSOVO": "XKX",
    "KYRGYZSTAN": "KGZ", "KYRGYZREPUBLIC": "KGZ",
    "MICRONESIA": "FSM", "MICRONESIAFEDERATEDSTATESOF": "FSM",
    "GAMBIA": "GMB", "THEGAMBIA": "GMB",
    "GREENLAND": "GRL",
    "SOMALILAND": "SOM",
    "SAINTMARTINFRENCHPART": "MAF",
    "UNITEDSTATESVIRGINISLANDS": "VIR", "BRITISHVIRGINISLANDS": "VGB",
    "SAOTOMEANDPRINCIPE": "STP",
    "TAIWAN": "TWN", "TAIWANPROVINCEOFCHINA": "TWN",
    "HONGKONG": "HKG", "HONGKONGSAR": "HKG", "HONGKONGCHINA": "HKG",
    "MACAO": "MAC", "MACAU": "MAC", "MACAOSAR": "MAC",
    "MACEDONIATHEFORMERYUGOSLAVREPUBLIC": "MKD",
    "SRILANKA": "LKA",
    "KOREADEMOCRATICPEOPLESREPUBLICOF": "PRK", "NORTHKOREA": "PRK",
    "MYANMAR": "MMR", "BURMA": "MMR",
    "PAPUANEWGUINEA": "PNG",
    "COOKISLANDS": "COK", "NEWCALEDONIA": "NCL", "FRENCHPOLYNESIA": "PYF",
    "GUINEA": "GIN", "GUINEABISSAU": "GNB",
    "CENTRALAFRICANREPUBLIC": "CAF", "EQUATORIALGUINEA": "GNQ",
    "BURKINAFASO": "BFA", "TANZANIAUNITEDREPUBLICOF": "TZA",
    "CURACAO": "CUW", "SINTMAARTEN": "SXM",
}


@lru_cache(maxsize=1)
def _pycountry_map():
    import pycountry
    m = {}
    for c in pycountry.countries:
        m.setdefault(norm(c.name), c.alpha_3)
        if getattr(c, "common_name", None):
            m.setdefault(norm(c.common_name), c.alpha_3)
        if getattr(c, "official_name", None):
            m.setdefault(norm(c.official_name), c.alpha_3)
    return m


def name_to_iso3(name: str):
    """国家名 -> ISO3; 无法匹配返回 None。"""
    if not isinstance(name, str):
        return None
    key = norm(name)
    if key in {"WORLD", "GLOBAL", "TOTAL", "UNITEDNATIONS", "GLOBALTOTAL"}:
        return None
    if key in NAME_OVERRIDES:
        return NAME_OVERRIDES[key]
    pm = _pycountry_map()
    if key in pm:
        return pm[key]
    return None


def read_emissions():
    """读取 Figure 4a / 4c 与 Figure 3 全部 source sheet, 返回国家级排放 DataFrame。"""
    f4 = os.path.join(CLBR_DIR, "Figure 4.xlsx")
    f3 = os.path.join(CLBR_DIR, "Figure 3.xlsx")

    # --- Figure 4a: 国家总排放 (kg) ---
    a = pd.read_excel(f4, sheet_name="Figure 4a_ClBr-PAH emissions ")
    a.columns = ["country", "clbr_total_kg"]
    a["clbr_total_kg"] = pd.to_numeric(a["clbr_total_kg"], errors="coerce")
    a = a.dropna(subset=["country"])

    # --- Figure 4c: 人均 (g/cap) ---
    c = pd.read_excel(f4, sheet_name="Figure 4c")
    c.columns = ["country", "clbr_percap_g"]
    c["clbr_percap_g"] = pd.to_numeric(c["clbr_percap_g"], errors="coerce")
    c = c.dropna(subset=["country"])

    # --- Figure 3: per-source Cl/Br (g), 合并 3a (stack gas) + 3b (i-PM) ---
    xl = pd.ExcelFile(f3)
    src_sheets = [s for s in xl.sheet_names if re.match(r"Figure 3[ab]_", s)]
    cl_sum, br_sum = {}, {}
    for s in src_sheets:
        df = pd.read_excel(f3, sheet_name=s, header=0)
        df = df.dropna(subset=[df.columns[0]])
        df.columns = ["country", "cl_g", "br_g", "total_col"]
        df["country"] = df["country"].astype(str).str.strip().str.upper()
        df["cl_g"] = pd.to_numeric(df["cl_g"], errors="coerce")
        df["br_g"] = pd.to_numeric(df["br_g"], errors="coerce")
        for _, r in df.iterrows():
            cn = r["country"]
            cl_sum[cn] = cl_sum.get(cn, 0.0) + (r["cl_g"] if pd.notna(r["cl_g"]) else 0.0)
            br_sum[cn] = br_sum.get(cn, 0.0) + (r["br_g"] if pd.notna(r["br_g"]) else 0.0)

    f3_rows = []
    for cn in set(cl_sum) | set(br_sum):
        cl = cl_sum.get(cn, 0.0)
        br = br_sum.get(cn, 0.0)
        f3_rows.append({"country": cn, "cl_sum_g": cl, "br_sum_g": br,
                        "clbr_sum_g": cl + br})
    f3 = pd.DataFrame(f3_rows)
    f3["cl_share"] = np.where(f3["clbr_sum_g"] > 0,
                              f3["cl_sum_g"] / f3["clbr_sum_g"], np.nan)
    f3["br_share"] = np.where(f3["clbr_sum_g"] > 0,
                              f3["br_sum_g"] / f3["clbr_sum_g"], np.nan)

    # 合并 (用规范化名连接, 规避大小写差异)
    a["name_key"] = a["country"].map(norm)
    c["name_key"] = c["country"].map(norm)
    f3["name_key"] = f3["country"].map(norm)

    em = a.merge(c, on="name_key", how="outer", suffixes=("", "_c"))
    # 保留非缺失的 country 显示名
    em["country"] = em["country"].combine_first(em["country_c"])
    em = em.drop(columns=[col for col in ["country_c"] if col in em.columns])
    em = em.merge(f3.drop(columns=["country"]), on="name_key", how="left")
    em["iso3"] = em["name_key"].map(lambda k: None if pd.isna(k) else None)
    em["iso3"] = em["country"].map(name_to_iso3).combine_first(
        em["country"].map(name_to_iso3))
    return em


def main():
    cfg.ensure_dirs()
    em = read_emissions()
    print(f"=== 排放 country 行数: {len(em)} ===")
    print(f"  clbr_total_kg 非缺失: {em['clbr_total_kg'].notna().sum()}")
    print(f"  clbr_percap_g 非缺失: {em['clbr_percap_g'].notna().sum()}")
    print(f"  Figure3 合并后国家数: {em['cl_sum_g'].notna().sum()}")

    unmatched = sorted(set(em.loc[em["iso3"].isna(), "country"]))
    print(f"\n=== 未匹配 ISO3 ({len(unmatched)}) ===")
    print(unmatched)

    # 一致性: Figure3 加总(g->kg) vs Figure4a(kg)
    v = em[em["clbr_sum_g"].notna() & em["clbr_total_kg"].notna()].copy()
    v["sum_kg"] = v["clbr_sum_g"] / 1000.0
    v["ratio"] = v["sum_kg"] / v["clbr_total_kg"].replace(0, np.nan)
    print(f"\n=== Figure3 加总 vs Figure4a (kg) 一致性 ===")
    print(f"  可对比国家数: {len(v)}, ratio 中位数: {v['ratio'].median():.4f}, "
          f"P10-P90: {v['ratio'].quantile(0.1):.4f}-{v['ratio'].quantile(0.9):.4f}")
    print(v.head(8)[["country", "clbr_total_kg", "sum_kg", "ratio"]].to_string())

    em.to_csv(os.path.join(OUT, "clbr_emissions_country.csv"),
              index=False, encoding="utf-8-sig")
    print("\nSaved: output/clbr_emissions_country.csv")


if __name__ == "__main__":
    main()
