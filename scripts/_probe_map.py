import os
from cartopy.io import shapereader

path = r"C:\Users\admin\.local\share\cartopy\shapefiles\natural_earth\cultural\ne_110m_admin_0_countries.shp"
print("exists:", os.path.isfile(path))
reader = shapereader.Reader(path)
rows = list(reader.records())
print("n_records:", len(rows))
r0 = rows[0]
print("attr keys:", list(r0.attributes.keys()))
for key in ["ADM0_A3", "ISO_A3", "NAME", "ADMIN", "SOV_A3"]:
    print(f"  {key}:", r0.attributes.get(key))
# 看与面板 iso3 匹配情况
import pandas as pd
iso3s = pd.read_csv(r"d:\doc\PAHs\output\panel_covariates.csv")["iso3"].unique()
print("panel n_iso3:", len(iso3s))
attr_iso = set(str(r.attributes.get("ISO_A3","")).strip() for r in rows)
attr_adm = set(str(r.attributes.get("ADM0_A3","")).strip() for r in rows)
import random
print("sample panel iso3:", list(iso3s)[:5])
print("ISO_A3 in attr (sample):", list(attr_iso)[:5])
print("overlap with ISO_A3:", len(set(iso3s) & attr_iso))
print("overlap with ADM0_A3:", len(set(iso3s) & attr_adm))
