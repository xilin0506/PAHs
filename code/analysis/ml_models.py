"""
ml_models.py — 机器学习协议 (分析指南 §5)

目标: 用 5 个 ML 模型预测 log(ASIR), 并用三种"外验证"评估泛化:
  (1) Nested GroupKFold (外 5 / 内 3) —— 国家分组, 内层 GridSearchCV 调参
  (2) 时间外验证 (train year<=2016 / test year>=2017)
  (3) 大洲地区外验证 (LeaveOneGroupOut, 分组=大洲)

严格遵守硬约束:
  R-01 全局种子固定 (cfg.SEED, 所有模型 random_state=SEED)
  R-02 交叉验证按国家分组 (GroupKFold), 绝不随机行拆分
  R-03 防泄漏: 预处理 (StandardScaler) 用 sklearn Pipeline 封装,
        CV/时间验证内只在训练折 fit; 线性/MLP 缩放, 树模型跳过缩放
  R-04 时间外验证切分 (year<=2016 训练, year>=2017 测试)
  R-05 特征黑名单 (iso3/country_name/cases/asir 绝不进入特征);
        iso3 仅作 GroupKFold 分组键
  R-06 (随附) 结果全部落盘, 最佳模型对象+训练数据缓存供 Task 8 XAI 复用

输入: output/panel_covariates.csv
输出:
  output/tables/table_ml_performance.csv (5 行, 三种验证 + best_params)
  output/tables/ml_best_model.txt        (时间外 RMSE 最低的模型名)
  output/cache/ml_best_model.pkl          (fitted pipeline + 特征列 + X_train/y_train)
"""
import os
import importlib.util
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import joblib
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
# 加载配置 (importlib, 因文件名以数字开头不能直接 import)
# ------------------------------------------------------------------ #
_CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

# R-01 全局种子
np.random.seed(cfg.SEED)

# GridSearchCV 并行度: Windows 下多进程偶发不稳定, 数据量小, 用 1 稳妥
N_JOBS = 1

# ------------------------------------------------------------------ #
# ISO3 -> 大洲 映射 (地区外验证 LeaveOneGroupOut; §5.3)
# 覆盖面板全部 169 国; 未列出者归 "Other"
# ------------------------------------------------------------------ #
CONTINENT_MAP = {
    # ---- 亚洲 Asia ----
    "AFG": "Asia", "ARE": "Asia", "ARM": "Asia", "AZE": "Asia", "BGD": "Asia",
    "BHS": "Asia", "BRN": "Asia", "BTN": "Asia", "CHN": "Asia", "CYP": "Asia",
    "GEO": "Asia", "IDN": "Asia", "IND": "Asia", "IRN": "Asia", "IRQ": "Asia",
    "ISR": "Asia", "JOR": "Asia", "JPN": "Asia", "KAZ": "Asia", "KGZ": "Asia",
    "KHM": "Asia", "KOR": "Asia", "KWT": "Asia", "LAO": "Asia", "LBN": "Asia",
    "LKA": "Asia", "MMR": "Asia", "MNG": "Asia", "MYS": "Asia", "NPL": "Asia",
    "OMN": "Asia", "PAK": "Asia", "PHL": "Asia", "PRK": "Asia", "PSE": "Asia",
    "QAT": "Asia", "SAU": "Asia", "SYR": "Asia", "THA": "Asia", "TJK": "Asia",
    "TKM": "Asia", "TLS": "Asia", "TUR": "Asia", "TWN": "Asia", "UZB": "Asia",
    "VNM": "Asia", "YEM": "Asia",
    # ---- 欧洲 Europe ----
    "ALB": "Europe", "AUT": "Europe", "BEL": "Europe", "BGR": "Europe",
    "BIH": "Europe", "BLR": "Europe", "CHE": "Europe", "CZE": "Europe",
    "DEU": "Europe", "DNK": "Europe", "ESP": "Europe", "EST": "Europe",
    "FIN": "Europe", "FRA": "Europe", "GBR": "Europe", "GRC": "Europe",
    "HRV": "Europe", "HUN": "Europe", "IRL": "Europe", "ISL": "Europe",
    "ITA": "Europe", "LTU": "Europe", "LUX": "Europe", "LVA": "Europe",
    "MDA": "Europe", "MKD": "Europe", "MNE": "Europe", "NLD": "Europe",
    "NOR": "Europe", "POL": "Europe", "PRT": "Europe", "ROU": "Europe",
    "RUS": "Europe", "SRB": "Europe", "SVK": "Europe", "SVN": "Europe",
    "SWE": "Europe", "UKR": "Europe",
    # ---- 非洲 Africa ----
    "AGO": "Africa", "BDI": "Africa", "BEN": "Africa", "BFA": "Africa",
    "BWA": "Africa", "CAF": "Africa", "CIV": "Africa", "CMR": "Africa",
    "COD": "Africa", "COG": "Africa", "DJI": "Africa", "DZA": "Africa",
    "EGY": "Africa", "ERI": "Africa", "ETH": "Africa", "GAB": "Africa",
    "GHA": "Africa", "GIN": "Africa", "GMB": "Africa", "GNB": "Africa",
    "GNQ": "Africa", "KEN": "Africa", "LBR": "Africa", "LBY": "Africa",
    "LSO": "Africa", "MAR": "Africa", "MDG": "Africa", "MLI": "Africa",
    "MOZ": "Africa", "MRT": "Africa", "MWI": "Africa", "NAM": "Africa",
    "NER": "Africa", "NGA": "Africa", "RWA": "Africa", "SDN": "Africa",
    "SEN": "Africa", "SLE": "Africa", "SOM": "Africa", "SSD": "Africa",
    "SWZ": "Africa", "TCD": "Africa", "TGO": "Africa", "TUN": "Africa",
    "TZA": "Africa", "UGA": "Africa", "ZAF": "Africa", "ZMB": "Africa",
    "ZWE": "Africa",
    # ---- 北美 North America (含中美/加勒比) ----
    "BLZ": "North America", "CAN": "North America", "CRI": "North America",
    "CUB": "North America", "DOM": "North America", "GRL": "North America",
    "GTM": "North America", "HND": "North America", "HTI": "North America",
    "JAM": "North America", "MEX": "North America", "NIC": "North America",
    "PAN": "North America", "PRI": "North America", "SLV": "North America",
    "TTO": "North America", "USA": "North America",
    # ---- 南美 South America ----
    "ARG": "South America", "BOL": "South America", "BRA": "South America",
    "CHL": "South America", "COL": "South America", "ECU": "South America",
    "GUY": "South America", "PER": "South America", "PRY": "South America",
    "SUR": "South America", "URY": "South America", "VEN": "South America",
    # ---- 大洋洲 Oceania ----
    "AUS": "Oceania", "FJI": "Oceania", "NZL": "Oceania", "PNG": "Oceania",
    "SLB": "Oceania", "VUT": "Oceania",
}


# ------------------------------------------------------------------ #
# 评估指标
# ------------------------------------------------------------------ #
def _metrics(y_true, y_pred):
    """返回 (r2, rmse, mae, spearman)。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r2 = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = mean_absolute_error(y_true, y_pred)
    if np.std(y_pred) == 0 or len(y_true) < 3:
        sp = np.nan
    else:
        sp = spearmanr(y_true, y_pred).correlation
    return r2, rmse, mae, sp


# ------------------------------------------------------------------ #
# 模型工厂: 返回 (base_estimator, needs_scaling, param_grid)
# param_grid 的键加上 'model__' 前缀以匹配 Pipeline
# ------------------------------------------------------------------ #
def make_estimator(name):
    seed = cfg.SEED
    grid = cfg.ML_MODELS[name]
    if name == "ElasticNet":
        est = ElasticNet(random_state=seed, max_iter=10000)
        needs_scaling = True
    elif name == "RandomForest":
        est = RandomForestRegressor(random_state=seed, n_jobs=1)
        needs_scaling = False
    elif name == "XGBoost":
        est = XGBRegressor(random_state=seed, verbosity=0, n_jobs=1,
                           tree_method="hist")
        needs_scaling = False
    elif name == "LightGBM":
        est = LGBMRegressor(random_state=seed, verbosity=-1, n_jobs=1,
                            min_child_samples=20)
        needs_scaling = False
    elif name == "MLP":
        est = MLPRegressor(random_state=seed, max_iter=2000, early_stopping=True)
        needs_scaling = True
    else:
        raise ValueError(f"未知模型 {name}")
    param_grid = {f"model__{k}": v for k, v in grid.items()}
    return est, needs_scaling, param_grid


def make_pipeline(name):
    """R-03 防泄漏: scaler+estimator 封装为 Pipeline; scaler 仅在 fit 时用训练折统计量。"""
    est, needs_scaling, param_grid = make_estimator(name)
    steps = []
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", est))
    return Pipeline(steps), param_grid


# ------------------------------------------------------------------ #
# (2) Nested GroupKFold: 外 5 折评估, 每折内 3 折 GridSearchCV 调参
# ------------------------------------------------------------------ #
def nested_cv(name, X, y, groups):
    outer = GroupKFold(n_splits=cfg.CV_OUTER_FOLDS)
    fold_metrics = []
    for tr_idx, te_idx in outer.split(X, y, groups):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        g_tr = groups.iloc[tr_idx]

        pipe, param_grid = make_pipeline(name)
        inner = GroupKFold(n_splits=cfg.CV_INNER_FOLDS)
        gs = GridSearchCV(
            pipe, param_grid,
            scoring="neg_root_mean_squared_error",
            cv=inner.split(X_tr, y_tr, g_tr),  # R-02 内层也按国家分组
            n_jobs=N_JOBS, refit=True,
        )
        # R-03: GridSearchCV 内 Pipeline 只在各内层训练折 fit scaler
        gs.fit(X_tr, y_tr)
        pred = gs.predict(X_te)  # 用 best_estimator_ 在外层测试折预测
        fold_metrics.append(_metrics(y_te, pred))

    arr = np.array(fold_metrics, dtype=float)
    mean = np.nanmean(arr, axis=0)
    return {"cv_r2": mean[0], "cv_rmse": mean[1],
            "cv_mae": mean[2], "cv_spearman": mean[3]}


# ------------------------------------------------------------------ #
# 内层调参 (在给定训练集上) -> 返回 best_params_ 与 fitted best_estimator_
# 用于时间外验证 / 地区外验证 / 最终缓存
# ------------------------------------------------------------------ #
def tune_on(name, X_tr, y_tr, g_tr):
    pipe, param_grid = make_pipeline(name)
    inner = GroupKFold(n_splits=cfg.CV_INNER_FOLDS)
    gs = GridSearchCV(
        pipe, param_grid,
        scoring="neg_root_mean_squared_error",
        cv=inner.split(X_tr, y_tr, g_tr),
        n_jobs=N_JOBS, refit=True,
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_


# ------------------------------------------------------------------ #
# (3) 时间外验证: train year<=2016, test year>=2017 (R-04)
# ------------------------------------------------------------------ #
def time_holdout(name, data, feat_cols):
    train = data[data["year"] <= cfg.TIME_SPLIT_TRAIN_MAX]
    test = data[data["year"] >= cfg.TIME_SPLIT_TEST_MIN]
    X_tr, y_tr, g_tr = train[feat_cols], train[cfg.ML_TARGET], train["iso3"]
    X_te, y_te = test[feat_cols], test[cfg.ML_TARGET]
    # R-03: scaler 仅在 train 上 fit (Pipeline 内); best_params 来自 train 内层 CV
    best_est, best_params = tune_on(name, X_tr, y_tr, g_tr)
    pred = best_est.predict(X_te)
    r2, rmse, mae, sp = _metrics(y_te, pred)
    return ({"time_r2": r2, "time_rmse": rmse, "time_mae": mae, "time_spearman": sp},
            best_params)


# ------------------------------------------------------------------ #
# (4) 大洲地区外验证: LeaveOneGroupOut, 分组=大洲
# ------------------------------------------------------------------ #
def region_holdout(name, data, feat_cols):
    logo = LeaveOneGroupOut()
    regions = data["continent"].values
    fold_metrics = []
    for tr_idx, te_idx in logo.split(data, groups=regions):
        train = data.iloc[tr_idx]
        test = data.iloc[te_idx]
        X_tr, y_tr, g_tr = train[feat_cols], train[cfg.ML_TARGET], train["iso3"]
        X_te, y_te = test[feat_cols], test[cfg.ML_TARGET]
        # 若留出的大洲国家数不足内层折数, 则内层 CV 仍在训练大洲的国家上做, 无泄漏
        best_est, _ = tune_on(name, X_tr, y_tr, g_tr)
        pred = best_est.predict(X_te)
        fold_metrics.append(_metrics(y_te, pred))
    arr = np.array(fold_metrics, dtype=float)
    mean = np.nanmean(arr, axis=0)
    return {"region_r2": mean[0], "region_rmse": mean[1],
            "region_mae": mean[2], "region_spearman": mean[3]}


# ------------------------------------------------------------------ #
# MLP 去除 year 的敏感性诊断 (时间外 R² 高是否由 year 时间趋势驱动)
# ------------------------------------------------------------------ #
def year_sensitivity(data, feat_cols):
    """对 MLP 分别用「含 year / 不含 year」两套特征跑时间外 + 地区外验证。

    用于诊断: 时间外 R² 高、地区外 R² 低, 是否主要由 year 特征贡献的时间趋势
    外推造成 (而非真实的暴露-结局泛化信号)。
    """
    name = "MLP"
    feat_no_year = [c for c in feat_cols if c != "year"]
    rows = []
    for tag, feats in [("with_year", feat_cols), ("without_year", feat_no_year)]:
        time_res, _ = time_holdout(name, data, feats)
        region_res = region_holdout(name, data, feats)
        row = {"setting": tag, "n_features": len(feats),
               "features": ",".join(feats)}
        row.update(time_res)
        row.update(region_res)
        rows.append(row)
        print(f"  [MLP/{tag}] n_feat={len(feats)}  "
              f"time_r2={time_res['time_r2']:.4f}  "
              f"region_r2={region_res['region_r2']:.4f}")
    return rows


# ------------------------------------------------------------------ #
# 主流程
# ------------------------------------------------------------------ #
def main():
    cfg.ensure_dirs()
    path = os.path.join(cfg.PANEL_DIR, "panel_covariates.csv")
    if not os.path.isfile(path):
        raise SystemExit("缺少 panel_covariates.csv, 请先运行 build_panel.py")
    panel = pd.read_csv(path)

    # -------- SubTask 7.1: 特征矩阵构建 --------
    # sex_female = (sex=="female") 0/1 编码
    panel["sex_female"] = (panel["sex"].str.lower() == "female").astype(int)

    feat_cols = list(cfg.ML_FEATURES)             # 白名单
    raw_needed = [c for c in feat_cols if c != "sex_female"]  # 需无缺失的原始列

    # R-05: 断言黑名单绝不在特征中
    for bl in cfg.ML_FEATURE_BLACKLIST:
        assert bl not in feat_cols, f"R-05 违规: 黑名单列 {bl} 出现在特征中"

    # 完整病例: 白名单原始列 + target 无缺失
    need = raw_needed + [cfg.ML_TARGET]
    data = panel.dropna(subset=need).copy().reset_index(drop=True)

    # 大洲映射 (地区外验证用)
    data["continent"] = data["iso3"].map(CONTINENT_MAP).fillna("Other")

    X = data[feat_cols].copy()
    y = data[cfg.ML_TARGET].copy()
    groups = data["iso3"].copy()

    print("=" * 70)
    print(f"特征 (ML_FEATURES, {len(feat_cols)}): {feat_cols}")
    print(f"目标 (ML_TARGET): {cfg.ML_TARGET}")
    print(f"黑名单 (R-05, 已排除): {cfg.ML_FEATURE_BLACKLIST}")
    print(f"完整病例样本: N={len(data)} 行, 国家={groups.nunique()}, "
          f"大洲={data['continent'].nunique()} ({sorted(data['continent'].unique())})")
    n_tr = (data['year'] <= cfg.TIME_SPLIT_TRAIN_MAX).sum()
    n_te = (data['year'] >= cfg.TIME_SPLIT_TEST_MIN).sum()
    print(f"时间外切分 (R-04): train(<= {cfg.TIME_SPLIT_TRAIN_MAX})={n_tr}, "
          f"test(>= {cfg.TIME_SPLIT_TEST_MIN})={n_te}")
    print("=" * 70)

    rows = []
    for name in cfg.ML_MODELS.keys():
        print(f"\n>>> 模型: {name}")
        # (1) Nested GroupKFold
        cv_res = nested_cv(name, X, y, groups)
        print(f"    [Nested CV]  R2={cv_res['cv_r2']:.4f} "
              f"RMSE={cv_res['cv_rmse']:.4f} MAE={cv_res['cv_mae']:.4f} "
              f"Spearman={cv_res['cv_spearman']:.4f}")
        # (2) 时间外验证
        time_res, best_params = time_holdout(name, data, feat_cols)
        print(f"    [Time hold]  R2={time_res['time_r2']:.4f} "
              f"RMSE={time_res['time_rmse']:.4f} MAE={time_res['time_mae']:.4f} "
              f"Spearman={time_res['time_spearman']:.4f}")
        # (3) 大洲地区外验证
        region_res = region_holdout(name, data, feat_cols)
        print(f"    [Region hold] R2={region_res['region_r2']:.4f} "
              f"RMSE={region_res['region_rmse']:.4f} MAE={region_res['region_mae']:.4f} "
              f"Spearman={region_res['region_spearman']:.4f}")
        print(f"    best_params (time-holdout tuning): {best_params}")

        row = {"model": name}
        row.update(cv_res)
        row.update(time_res)
        row.update(region_res)
        row["best_params"] = str(best_params)
        rows.append(row)

    perf = pd.DataFrame(rows, columns=[
        "model", "cv_r2", "cv_rmse", "cv_mae", "cv_spearman",
        "time_r2", "time_rmse", "time_mae", "time_spearman",
        "region_r2", "region_rmse", "region_mae", "region_spearman",
        "best_params",
    ])
    perf_path = os.path.join(cfg.TABLE_DIR, "table_ml_performance.csv")
    perf.to_csv(perf_path, index=False)
    print(f"\nSaved: {perf_path}  ({len(perf)} 行)")

    # -------- SubTask 7.4: 最佳模型 = 时间外验证 RMSE 最低 --------
    best_idx = perf["time_rmse"].idxmin()
    best_name = perf.loc[best_idx, "model"]
    best_txt = os.path.join(cfg.TABLE_DIR, "ml_best_model.txt")
    with open(best_txt, "w", encoding="utf-8") as f:
        f.write(best_name + "\n")
    print(f"最佳模型 (time-holdout RMSE 最低): {best_name}  -> {best_txt}")

    # 用时间外训练集调参并在 train(<=2016) 上拟合最佳模型, 缓存供 Task 8
    train = data[data["year"] <= cfg.TIME_SPLIT_TRAIN_MAX]
    X_train, y_train = train[feat_cols], train[cfg.ML_TARGET]
    g_train = train["iso3"]
    best_pipe, best_params = tune_on(best_name, X_train, y_train, g_train)

    cache_obj = {
        "model_name": best_name,
        "pipeline": best_pipe,          # fitted (含 scaler if any)
        "features": feat_cols,
        "target": cfg.ML_TARGET,
        "best_params": best_params,
        "X_train": X_train.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "seed": cfg.SEED,
    }
    pkl_path = os.path.join(cfg.CACHE_DIR, "ml_best_model.pkl")
    joblib.dump(cache_obj, pkl_path)
    print(f"缓存最佳模型对象: {pkl_path} "
          f"(pipeline + features + X_train/y_train, N_train={len(X_train)})")

    # ---- MLP 去除 year 的敏感性诊断 (时间外 R² 高是否由 year 时间趋势驱动) ----
    print("\n>>> MLP year 敏感性 (诊断时间外/地区外 R² 差异来源)")
    ys_rows = year_sensitivity(data, feat_cols)
    ys_out = pd.DataFrame(ys_rows)
    ys_path = os.path.join(cfg.TABLE_DIR, "table_mlp_year_sensitivity.csv")
    ys_out.to_csv(ys_path, index=False)
    print(f"Saved: {ys_path}")

    print("\n完成: 5 模型 x 3 种验证 全部通过。")


if __name__ == "__main__":
    main()
