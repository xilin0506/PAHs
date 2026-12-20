"""clbr_inspect.py — 检查 Cl/Br-PAH 工作簿的 sheet 结构、列名与示例值（不修改原始文件）。"""
import os
import pandas as pd

BASE = r"d:\doc\PAHs\全球各个国家地区CIBrPAHs排放量"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

for fname in ["Figure 3.xlsx", "Figure 4.xlsx", "Figure 5.xlsx"]:
    path = os.path.join(BASE, fname)
    print("\n" + "=" * 80)
    print(f"FILE: {fname}")
    xl = pd.ExcelFile(path)
    print("SHEETS:", xl.sheet_names)
    for sh in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=sh, header=None)
        print(f"\n--- sheet '{sh}': shape={df.shape} ---")
        print("cols (rows 0-2):")
        print(df.head(3).to_string(max_colwidth=30))
