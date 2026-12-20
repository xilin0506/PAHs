"""
24_gems_exposure.py — GEMS 40 种 PAH 国家级排放聚合 + BaP 毒性当量加权

输入:
  output/gems/csv/GEMS_{Compound}_{year}.csv   (1680 个, 部门级排放, 单位 Mg)
  GEMS_31种PAHs_BaP加权参数_甲状腺癌研究.xlsx     (40 种化合物 推荐BaP权重)

输出:
  output/gems/country_exposure_gems.csv
      columns: iso3, year, bap_eq_gems (Mg)
  另存: output/gems/country_exposure_gems_compound.csv
      columns: iso3, year, compound, emission (Mg)   (供单化合物敏感性分析)

合成口径:
  BaP_eq[c, t] = Σ_i 排放_i[c, t] × TEF_i   (TEF 取权重表「推荐BaP权重」)
  其中 排放_i[c, t] = Σ_{sector,fuel} Value_i   (按 Country/Region 加总)
"""
import os
import re
import glob
import importlib.util

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DIR = os.path.join(BASE_DIR, "output", "gems", "csv")
OUT_DIR = os.path.join(BASE_DIR, "output", "gems")
XLSX = os.path.join(BASE_DIR, "GEMS_31种PAHs_BaP加权参数_甲状腺癌研究.xlsx")

# 国家名 -> iso3 手动补丁 (pycountry 匹配不到或易错的名字)
MANUAL_ISO3 = {
    "Bahamas, The": "BHS",
    "Bolivia": "BOL",
    "Brunei": "BRN",
    "Cape Verde": "CPV",
    "China (including Hong Kong, Macao, and Taiwan)": "CHN",
    "Congo DR (Democratic Republic of the)": "COD",
    "Cote d'Ivoire": "CIV",
    "Curacao": "CUW",
    "Czechia": "CZE",
    "Eswatini": "SWZ",
    "Faeroe Islands": "FRO",
    "Falkland Islands (Islas Malvinas)": "FLK",
    "Gambia, The": "GMB",
    "Guinea-Bissau": "GNB",
    "Hong Kong": "HKG",
    "Iran": "IRN",
    "Laos": "LAO",
    "Macao": "MAC",
    "Macedonia": "MKD",
    "Micronesia": "FSM",
    "Moldova": "MDA",
    "Myanmar (Burma)": "MMR",
    "Netherlands Antilles": "ANT",
    "Palestinian Territories": "PSE",
    "Pitcairn Islands": "PCN",
    "Russia": "RUS",
    "Serbia and Montenegro": "SCG",
    "South Korea": "KOR",
    "St. Helena": "SHN",
    "St. Kitts and Nevis": "KNA",
    "St. Lucia": "LCA",
    "St. Pierre and Miquelon": "SPM",
    "St. Vincent and the Grenadines": "VCT",
    "Swaziland": "SWZ",
    "Syria": "SYR",
    "Taiwan": "TWN",
    "Tanzania": "TZA",
    "Timor Leste": "TLS",
    "Turkey": "TUR",
    "Venezuela": "VEN",
    "Vietnam": "VNM",
}


def name_to_iso3(name: str):
    import pycountry
    if name in MANUAL_ISO3:
        return MANUAL_ISO3[name]
    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        pass
    try:
        res = pycountry.countries.search_fuzzy(name)
        if res:
            return res[0].alpha_3
    except Exception:
        pass
    return None


def main():
    w = pd.read_excel(XLSX)
    tef = dict(zip(w["英文名"], w["推荐BaP权重"].astype(float)))
    compounds = sorted(tef.keys())
    print(f"[weights] {len(tef)} compounds")
    for c in compounds:
        print(f"    {c:28s} TEF={tef[c]:.3f}")

    files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    print(f"[files] {len(files)} csv")

    # (compound, year) -> {country: total_emission}
    agg = {}
    for f in files:
        base = os.path.basename(f)
        m = re.match(r"GEMS_(.+)_(\d{4})\.csv", base)
        compound, year = m.group(1), int(m.group(2))
        df = pd.read_csv(f, usecols=["Country/Region", "Value"])
        agg[(compound, year)] = df.groupby("Country/Region")["Value"].sum()

    countries = sorted({c for (_, _), s in agg.items() for c in s.index})
    years = sorted({y for (_, y) in agg.keys()})
    print(f"[agg] countries={len(countries)}, years={years[0]}-{years[-1]}")

    # BaP_eq 加权合成 (长格式)
    rows = []
    for country in countries:
        for year in years:
            bap_eq = 0.0
            for compound in compounds:
                v = agg.get((compound, year), {}).get(country, 0.0)
                bap_eq += tef[compound] * float(v)
            rows.append((country, year, bap_eq))
    exp = pd.DataFrame(rows, columns=["country", "year", "bap_eq_gems"])

    # 单化合物排放长表 (供敏感性)
    comp_rows = []
    for (compound, year), s in agg.items():
        for country, v in s.items():
            comp_rows.append((country, year, compound, float(v)))
    comp = pd.DataFrame(comp_rows, columns=["country", "year", "compound", "emission"])

    # 国家名 -> iso3
    name2iso = {}
    missing = []
    for c in countries:
        iso = name_to_iso3(c)
        if iso is None:
            missing.append(c)
        else:
            name2iso[c] = iso
    print(f"[iso3] matched={len(name2iso)}, missing={len(missing)}")
    if missing:
        print("[iso3] MISSING (需手动补丁):")
        for c in missing:
            print("   ", c)

    exp["iso3"] = exp["country"].map(name2iso)
    comp["iso3"] = comp["country"].map(name2iso)

    exp_out = exp[["iso3", "year", "bap_eq_gems"]].dropna(subset=["iso3"])
    exp_out = exp_out.sort_values(["iso3", "year"]).reset_index(drop=True)
    comp_out = comp[["iso3", "year", "compound", "emission"]].dropna(subset=["iso3"])

    os.makedirs(OUT_DIR, exist_ok=True)
    exp_out.to_csv(os.path.join(OUT_DIR, "country_exposure_gems.csv"), index=False)
    comp_out.to_csv(os.path.join(OUT_DIR, "country_exposure_gems_compound.csv"), index=False)

    print(f"[save] country_exposure_gems.csv: {len(exp_out)} rows, "
          f"{exp_out['iso3'].nunique()} countries, "
          f"{exp_out['year'].min()}-{exp_out['year'].max()}")
    print(f"[save] country_exposure_gems_compound.csv: {len(comp_out)} rows")
    print(f"[summary] bap_eq_gems: min={exp_out['bap_eq_gems'].min():.3g}, "
          f"median={exp_out['bap_eq_gems'].median():.3g}, "
          f"max={exp_out['bap_eq_gems'].max():.3g} (Mg)")


if __name__ == "__main__":
    main()
