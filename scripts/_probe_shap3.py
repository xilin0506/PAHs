import os, importlib.util, numpy as np, pandas as pd
_BASE = os.path.dirname(os.path.abspath(__file__))
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
cfg = _load("cfg", os.path.join(_BASE, "00_config.py"))

# 1) 特征值范围 (近似重建用 panel; 注意缓存旧 log2_pah)
panel = pd.read_csv(os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"))
print("=== 特征值范围 (panel_covariates) ===")
for c in ["log2_pah","log_gdp","urban_pct","pm25_lag10_15","uhc_index","overweight_rate","year","sex_female"]:
    if c in panel.columns:
        print(f"{c:18s} min={panel[c].min():.3f}  max={panel[c].max():.3f}")

# 2) SHAP 明细值范围
d = pd.read_csv(os.path.join(cfg.TABLE_DIR, "shap_values_detail.csv"), encoding="utf-8-sig")
print("\n=== SHAP 值范围 (shap_values_detail) ===")
print(d.describe().loc[["min","max","mean","std"]].round(4).to_string())

# 3) RCS 表 & ALE 列
rcs = pd.read_csv(os.path.join(cfg.TABLE_DIR, "table_rcs_dose_response.csv"))
print("\n=== table_rcs_dose_response ===")
print("列:", list(rcs.columns))
print("sex 值:", rcs["sex"].unique() if "sex" in rcs else "无")
if "exposure" in rcs.columns or "caliber" in rcs.columns:
    print("口径列:", [c for c in rcs.columns if "exp" in c or "calib" in c or "group" in c])
print("行数:", len(rcs))

ale = pd.read_csv(os.path.join(cfg.TABLE_DIR, "ale_curve.csv"))
print("\n=== ale_curve ===")
print("列:", list(ale.columns))
