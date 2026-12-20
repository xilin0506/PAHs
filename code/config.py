"""
config.py — 全局配置与常量
项目代号: PAH_THYROID_2026
遵循分析指南 R-01: 固定随机种子。
"""
import os

# ---- R-01 随机种子 ----
SEED = 20260731

# ---- 路径 ----
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

# ---- data/ 目录结构 (raw=原始数据, derived=脚本生成) ----
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
DERIVED_DIR = os.path.join(DATA_DIR, "derived")
EXPOSURE_DIR = os.path.join(DERIVED_DIR, "exposure")
OUTCOME_DIR = os.path.join(DERIVED_DIR, "outcome")
COVARIATE_DIR = os.path.join(DERIVED_DIR, "covariates")
PANEL_DIR = os.path.join(DERIVED_DIR, "panel")

IHME_CSV = os.path.join(RAW_DIR, "ihme", "incidence",
                        "IHME-GBD_2023_DATA-c437ee83-1.csv")
TEF_XLSX = os.path.join(RAW_DIR, "gems", "tef",
                        "GEMS_TEF_weights_BaPeq_40compounds.xlsx")
GEMS_CSV_DIR = os.path.join(RAW_DIR, "gems", "csv")
GLOBOCAN_CSV = {
    "male": os.path.join(RAW_DIR, "globocan", "dataset-asr-inc-males-in-2024-thyroid.csv"),
    "female": os.path.join(RAW_DIR, "globocan", "dataset-asr-inc-females-in-2024-thyroid.csv"),
}
NE_SHP = os.path.join(RAW_DIR, "naturalearth", "ne_110m_admin_0_countries.shp")

# ---- 主分析期 ----
ANALYSIS_YEARS = list(range(2000, 2022))  # 2000-2021 (结局年)

# ---- 滞后窗口 (lag10_15) ----
# 甲状腺癌潜伏期长 (暴露 -> 临床诊断通常 >10 年), 主分析采用 t-15 ... t-10 的均值。
LAG = (10, 15)  # 使用 t-15 ... t-10 的均值

# ---- 化合物配置: 文件名前缀 / 子目录 / TEF (Nisbet & LaGoy 1992) ----
# 本阶段仅用 BaP; 其余保留供后续扩展。
COMPOUNDS = {
    "BaP":  {"prefix": "BaP",  "dir": "BAP",  "tef": 1.0},
    "BbF":  {"prefix": "BbF",  "dir": "BbF",  "tef": 0.1},
    "BkF":  {"prefix": "BkF",  "dir": "BkF",  "tef": 0.1},
    "IcdP": {"prefix": "IcdP", "dir": "Icdp", "tef": 0.1},
}

# 本阶段目标化合物
TARGET_COMPOUND = "BaP"

# ---- 主暴露口径 (complete-pah-thyroid-study spec) ----
# True: 主暴露 = 四种 PAHs 按 TEF 加权的毒性当量 BaP_eq; 单一 BaP 保留供 SEN-04
USE_TOXIC_EQUIVALENT = True

# ---- 人口加权 (PDF §3 Step1) ----
POP_DIR = None  # 延迟在 ensure_dirs 后由函数解析
POP_NC = None   # 人口网格 nc 路径; 见 population_nc_path()


def population_nc_path() -> str:
    """返回人口网格 nc 路径 (真实数据优先, 否则退化均匀近似)。"""
    pop_dir = os.path.join(OUTPUT_DIR, "population")
    real = os.path.join(pop_dir, "population.nc")
    approx = os.path.join(pop_dir, "population_uniform_approx.nc")
    if os.path.isfile(real):
        return real
    return approx  # 可能不存在; 调用方需检查


# ---- RCS 非线性检验 (PDF §4) ----
RCS_KNOT_QUANTILES = (0.05, 0.35, 0.65, 0.95)

# ---- 时间外验证切分 (PDF R-04) ----
TIME_SPLIT_TRAIN_MAX = 2016  # train: year <= 2016
TIME_SPLIT_TEST_MIN = 2017   # test:  year >= 2017

# ---- 交叉验证 (PDF R-02) ----
CV_OUTER_FOLDS = 5
CV_INNER_FOLDS = 3

# ---- 协变量 ----
CORE_COVARIATES = ["log_gdp", "urban_pct", "pm25_lag10_15"]
EXTRA_COVARIATES = ["uhc_index", "overweight_rate"]  # smoking_rate 太稀疏, 仅入面板不入模型

# ---- ML 特征白名单 / 黑名单 (PDF R-05) ----
# 白名单: 仅数值型变量 (年份可含)
ML_FEATURES = ["log2_pah", "log_gdp", "urban_pct", "pm25_lag10_15",
               "uhc_index", "overweight_rate", "year", "sex_female"]
ML_TARGET = "log_asir"
# 黑名单: 严禁作为特征
ML_FEATURE_BLACKLIST = ["iso3", "country_name", "cases", "asir"]

# ---- ML 模型清单与超参搜索空间 (PDF §5.2) ----
ML_MODELS = {
    "ElasticNet": {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.2, 0.5, 0.8]},
    "RandomForest": {"n_estimators": [100, 300], "max_depth": [5, 10]},
    "XGBoost": {"learning_rate": [0.01, 0.1], "max_depth": [4, 6, 8]},
    "LightGBM": {"num_leaves": [10, 31, 50], "learning_rate": [0.01, 0.1]},
    "MLP": {"hidden_layer_sizes": [(50,), (100, 50)], "alpha": [0.001, 0.01]},
}

# ---- 大洲映射 (地区外验证 LeaveOneGroupOut; PDF §5.3) ----
# ISO3 -> continent; 覆盖主要分析国家, 未列出者归 "Other"
CONTINENT_MAP_FILE = None  # 由 ml_models.py 内置字典处理

# ---- 小国阈值 (SEN-05) ----
SMALL_COUNTRY_POP_THRESHOLD = 1_000_000  # 人口 < 100 万剔除 (需人口数据; 无则按面板国家近似)

# ---- 缩尾分位 (SEN-08) ----
WINSOR_LIMITS = (0.01, 0.99)

# 排放 nc 文件名模板: v8.1_toxPOPs_PAH_{prefix}_{year}_TOTALS_emi.nc
NC_NAME_TEMPLATE = "v8.1_toxPOPs_PAH_{prefix}_{year}_TOTALS_emi.nc"

# 为覆盖 lag15_20 (SEN-01 最远期敏感性窗口) 与主 lag10_15, 暴露需读取的最早年份 = 2000 - 20 = 1980
EXPOSURE_YEARS = list(range(min(ANALYSIS_YEARS) - 20, max(ANALYSIS_YEARS) + 1))


def compound_nc_path(compound: str, year: int) -> str:
    cfg = COMPOUNDS[compound]
    fname = NC_NAME_TEMPLATE.format(prefix=cfg["prefix"], year=year)
    return os.path.join(BASE_DIR, cfg["dir"], "TOTALS_emi_nc", fname)


def ensure_dirs():
    for d in (OUTPUT_DIR, CACHE_DIR, FIG_DIR, TABLE_DIR):
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"SEED={SEED}")
    print(f"ANALYSIS_YEARS={ANALYSIS_YEARS[0]}..{ANALYSIS_YEARS[-1]}")
    print(f"EXPOSURE_YEARS={EXPOSURE_YEARS[0]}..{EXPOSURE_YEARS[-1]}")
    print(f"TARGET_COMPOUND={TARGET_COMPOUND}")
    print(f"Sample nc path exists:",
          os.path.isfile(compound_nc_path(TARGET_COMPOUND, 2020)))
