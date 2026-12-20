"""clbr_inspect2.py — 读取 Figure Notes 全文 + 检查 ASIR/WB/UHC 输出结构。"""
import os
import pandas as pd

BASE = r"d:\doc\PAHs\全球各个国家地区CIBrPAHs排放量"
OUT = r"d:\doc\PAHs\output"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

for fname, sh in [("Figure 3.xlsx", "Notes"), ("Figure 4.xlsx", "Notes"), ("Figure 5.xlsx", "Notes")]:
    path = os.path.join(BASE, fname)
    df = pd.read_excel(path, sheet_name=sh, header=None)
    print("=" * 70)
    print(f"{fname} :: {sh}")
    for i, row in df.iterrows():
        vals = [str(v) for v in row.tolist() if pd.notna(v)]
        print(vals)

print("\n\n===== asir_country.csv =====")
asir = pd.read_csv(os.path.join(OUT, "asir_country.csv"))
print("cols:", list(asir.columns))
print("shape:", asir.shape)
print(asir.head(3).to_string())
print("years:", sorted(asir["year"].unique()) if "year" in asir.columns else "n/a")

print("\n===== worldbank_covariates.csv =====")
wb = pd.read_csv(os.path.join(OUT, "worldbank_covariates.csv"), encoding="utf-8-sig")
print("cols:", list(wb.columns))
print("shape:", wb.shape)
wb18 = wb[wb["year"] == 2018]
print("2018 rows:", len(wb18), "countries:", wb18["iso3"].nunique() if "iso3" in wb18.columns else "n/a")
print(wb18.head(3).to_string())

print("\n===== who_uhc.csv =====")
uhc = pd.read_csv(os.path.join(OUT, "who_uhc.csv"), encoding="utf-8-sig")
print("cols:", list(uhc.columns), "shape:", uhc.shape)
if "year" in uhc.columns:
    print("years:", sorted(uhc["year"].unique()))

print("\n===== panel_final.parquet cols =====")
pn = pd.read_parquet(os.path.join(OUT, "data", "panel_final.parquet"))
print("cols:", list(pn.columns))
print("shape:", pn.shape)
print("iso3 nunique:", pn["iso3"].nunique())
