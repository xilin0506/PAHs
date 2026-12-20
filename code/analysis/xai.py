"""
xai_analysis.py — 可解释性 XAI (分析指南 §6)

对 Task 7 选出的最佳 ML 模型 (时间外验证 RMSE 最低) 做预测行为解释:
  SubTask 8.1  SHAP 全局重要性汇总         -> output/tables/shap_values.csv
  SubTask 8.2  主暴露 log2_pah 的 1D ALE 曲线 -> output/tables/ale_curve.csv
  SubTask 8.3  PAH×UHC / PAH×PM2.5 交互      -> output/tables/interaction_pah_uhc.csv
                                              output/tables/interaction_pah_pm25.csv

严格遵守硬约束:
  R-01 全局种子固定 (cfg.SEED), 所有随机操作 random_state=cfg.SEED。
  R-06 !!! 这些解释仅描述模型的**预测行为** (哪些输入驱动预测、如何随暴露变化),
       绝不构成**因果推断**。PAHs -> 甲状腺癌 的因果结论仅来自面板固定效应 (FE) 模型,
       XAI 结果不得被解读为"暴露导致发病"的因果证据。

上游 (Task 7):
  output/cache/ml_best_model.pkl : dict {model_name, pipeline(scaler+model),
       features(8), target, best_params, X_train(5414×8), y_train, seed}
  当前最佳模型 = MLP (含 StandardScaler)。非树模型 -> 对整个 pipeline.predict
  做黑盒 SHAP 解释 (背景集 kmeans/sample ≤100, 解释样本 ≤500); ALE / 交互
  部分依赖同样直接调用 pipeline.predict, 特征用**原始未缩放** DataFrame,
  因此 SHAP/ALE 的 feature_value 即原始值, 便于解读。
"""
import os
import importlib.util
import warnings

import numpy as np
import pandas as pd

import joblib
import shap

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
# 加载配置 (importlib, 因文件名以数字开头不能直接 import)
# ------------------------------------------------------------------ #
_CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

# R-01 全局种子
SEED = cfg.SEED
np.random.seed(SEED)

cfg.ensure_dirs()

PKL_PATH = os.path.join(cfg.CACHE_DIR, "ml_best_model.pkl")

# 树模型集合 (若最佳模型属于此列则用 TreeExplainer)
_TREE_MODELS = {"RandomForest", "XGBoost", "LightGBM"}

# 解释/背景/网格 规模控制 (确保数分钟内完成)
N_BACKGROUND = 100     # KernelExplainer 背景集大小
N_EXPLAIN = 400        # SHAP 解释样本大小 (≤500)
N_ALE_BINS = 20        # 1D ALE 分位区间数
N_2D_BINS = 5          # 2D 交互网格每维分位区间数
N_BOOT = 200           # ALE 区间局部效应 bootstrap 次数


# ================================================================== #
# 工具: 加载最佳模型
# ================================================================== #
def load_best_model():
    d = joblib.load(PKL_PATH)
    model_name = d["model_name"]
    pipeline = d["pipeline"]
    features = list(d["features"])
    target = d["target"]
    X_train = d["X_train"][features].copy()   # 保证列序一致
    y_train = d["y_train"]
    print(f"[载入] 最佳模型 = {model_name}; 目标 = {target}; "
          f"训练集 X = {X_train.shape}; 特征 = {features}")
    return model_name, pipeline, features, target, X_train, y_train


# ================================================================== #
# SubTask 8.1  SHAP 全局重要性
# ================================================================== #
def compute_shap(model_name, pipeline, features, X_train):
    """
    对最佳模型计算 SHAP 值。
      树模型 -> TreeExplainer (作用于底层 model, 输入需缩放后空间);
      非树模型 (MLP/ElasticNet) -> 黑盒解释整个 pipeline.predict,
                                    背景/解释样本均为**原始未缩放** DataFrame。
    输出长格式: 每特征一行, 全局重要性 = 解释样本上 |SHAP| 的均值。
    """
    rng = np.random.RandomState(SEED)

    # 解释样本 (≤N_EXPLAIN 行, 固定种子抽取)
    n_explain = min(N_EXPLAIN, len(X_train))
    explain_idx = rng.choice(len(X_train), size=n_explain, replace=False)
    X_explain = X_train.iloc[explain_idx].reset_index(drop=True)

    if model_name in _TREE_MODELS:
        # 树模型: 直接对底层 model 用 TreeExplainer。
        # 若 pipeline 含 scaler 需先变换; 树模型通常无 scaler。
        print("[SHAP] 使用 shap.TreeExplainer (树模型)")
        model = pipeline.named_steps["model"]
        # 若有 scaler, 变换到缩放空间; 无则原样
        if "scaler" in pipeline.named_steps and pipeline.named_steps["scaler"] is not None:
            X_trans = pipeline.named_steps["scaler"].transform(X_explain)
            X_trans = pd.DataFrame(X_trans, columns=features)
        else:
            X_trans = X_explain
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_trans)
        shap_matrix = np.asarray(sv)
        feature_value_df = X_explain  # 报告原始特征值
    else:
        # 非树模型: 黑盒解释整个 pipeline (predict 作用在原始特征上)。
        print("[SHAP] 使用黑盒 KernelExplainer 解释 pipeline.predict (非树模型)")
        # 用普通函数包装 predict, 输入 numpy -> 还原为带列名 DataFrame,
        # 避免 SHAP 试图给 Pipeline 设置 feature_names_in_ (版本不兼容) 报错。
        def _predict_fn(arr):
            X_df = pd.DataFrame(np.atleast_2d(arr), columns=features)
            return pipeline.predict(X_df)

        # 背景集: 用 kmeans 汇总为 N_BACKGROUND 个代表点 (控制耗时)
        n_bg = min(N_BACKGROUND, len(X_train))
        background = shap.kmeans(X_train, n_bg)
        explainer = shap.KernelExplainer(_predict_fn, background)
        # nsamples='auto' 会随特征数增大; 固定为较小值以控速
        sv = explainer.shap_values(X_explain, nsamples=100, silent=True)
        shap_matrix = np.asarray(sv)
        feature_value_df = X_explain

    # shap_matrix 形状 (n_explain, n_features)
    if shap_matrix.ndim == 3:  # 少数版本回归会多一维
        shap_matrix = shap_matrix[:, :, 0]

    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
    mean_feat_val = feature_value_df[features].mean(axis=0).values

    df = pd.DataFrame({
        "feature": features,
        "shap_value": mean_abs_shap,          # 全局重要性 = 平均 |SHAP|
        "mean_feature_value": mean_feat_val,
    })
    # 按重要性降序
    df = df.sort_values("shap_value", ascending=False).reset_index(drop=True)

    out_path = os.path.join(cfg.TABLE_DIR, "shap_values.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[写出] {out_path}")

    # 另存明细 (可选): 每行样本 × 每特征的 SHAP 值 (宽格式)
    detail = pd.DataFrame(shap_matrix, columns=features)
    detail_path = os.path.join(cfg.TABLE_DIR, "shap_values_detail.csv")
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    print(f"[写出] {detail_path} (明细, 可选)")

    return df


# ================================================================== #
# SubTask 8.2  主暴露 log2_pah 的 1D ALE 曲线
# ================================================================== #
def compute_ale_1d(pipeline, features, X_train, feat="log2_pah",
                   n_bins=N_ALE_BINS):
    """
    自实现 1D Accumulated Local Effects (ALE)。
    做法:
      1) 用 feat 的分位数将样本分为 n_bins 个区间 (边界 = 分位点)。
      2) 每个区间内, 对落入该区间的样本, 分别把 feat 替换为区间上界 z_k
         与下界 z_{k-1} 后调用 pipeline.predict, 取预测差的**均值** = 该区间局部效应。
      3) 从左到右累加各区间局部效应 -> 未中心化 ALE(边界)。
      4) 中心化: 减去按样本频数加权的均值 (使 sum(w*ALE)=0)。
    CID: 每区间局部效应的**样本标准误** (SE = sd/sqrt(n_k)), 逐段累加方差得到
         边界处累积 SE, ±1.96×SE 作为近似 CI (见脚本注释, 非严格 bootstrap)。
         另同时给出 bootstrap CI 以增稳。
    grid_point 报告为**区间中点** (原始 log2_pah 值)。
    """
    rng = np.random.RandomState(SEED)
    x = X_train[feat].values
    # 分位边界 (去重, 防止重复分位)
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(x, quantiles))
    K = len(edges) - 1
    if K < 1:
        raise ValueError(f"{feat} 分位区间不足, 无法计算 ALE")

    # 分配每个样本到区间 [edges[k], edges[k+1])
    bin_idx = np.clip(np.digitize(x, edges[1:-1], right=False), 0, K - 1)

    local_effect = np.zeros(K)       # 各区间局部效应均值
    local_se = np.zeros(K)           # 各区间局部效应标准误 (解析)
    local_boot = np.zeros((N_BOOT, K))  # bootstrap 局部效应
    n_k = np.zeros(K)

    for k in range(K):
        mask = bin_idx == k
        n_k[k] = mask.sum()
        if n_k[k] == 0:
            continue
        Xk = X_train[mask].copy()
        # 分别替换为下界 / 上界后预测
        Xlo = Xk.copy(); Xlo[feat] = edges[k]
        Xhi = Xk.copy(); Xhi[feat] = edges[k + 1]
        diff = pipeline.predict(Xhi[features]) - pipeline.predict(Xlo[features])
        local_effect[k] = diff.mean()
        if len(diff) > 1:
            local_se[k] = diff.std(ddof=1) / np.sqrt(len(diff))
        # bootstrap: 对 diff 重抽样求均值
        for b in range(N_BOOT):
            samp = rng.choice(diff, size=len(diff), replace=True)
            local_boot[b, k] = samp.mean()

    # 累加 -> 边界处 ALE (从 edges[0] 起, ALE(edges[0])=0)
    ale_bound = np.concatenate([[0.0], np.cumsum(local_effect)])  # 长度 K+1
    # bootstrap 累加得到边界处分布
    ale_boot_bound = np.concatenate(
        [np.zeros((N_BOOT, 1)), np.cumsum(local_boot, axis=1)], axis=1)

    # 解析 SE: 各区间独立近似, 边界方差 = 累加各段方差
    var_cum = np.concatenate([[0.0], np.cumsum(local_se ** 2)])
    se_bound = np.sqrt(var_cum)

    # 中心化: 用相邻边界均值作为区间代表, 按样本频数加权
    #   grid 用区间中点; 相应 ALE 值用两端边界均值
    mid = 0.5 * (edges[:-1] + edges[1:])                 # 长度 K
    ale_mid = 0.5 * (ale_bound[:-1] + ale_bound[1:])     # 长度 K
    ale_boot_mid = 0.5 * (ale_boot_bound[:, :-1] + ale_boot_bound[:, 1:])
    se_mid = 0.5 * (se_bound[:-1] + se_bound[1:])

    # 频数加权中心化常数
    w = n_k / n_k.sum()
    c = np.sum(w * ale_mid)
    ale_centered = ale_mid - c
    ale_boot_centered = ale_boot_mid - np.sum(w * ale_boot_mid, axis=1, keepdims=True)

    # bootstrap 2.5%/97.5% 分位 CI
    lo_boot = np.percentile(ale_boot_centered, 2.5, axis=0)
    hi_boot = np.percentile(ale_boot_centered, 97.5, axis=0)
    # 解析 ±1.96 SE CI (备用)
    lo_se = ale_centered - 1.96 * se_mid
    hi_se = ale_centered + 1.96 * se_mid

    # 采用 bootstrap CI 为主 (更稳健), 无法给出时退化到 SE 近似
    lower = np.where(np.isfinite(lo_boot), lo_boot, lo_se)
    upper = np.where(np.isfinite(hi_boot), hi_boot, hi_se)

    df = pd.DataFrame({
        "grid_point": mid,               # 区间中点 (原始 log2_pah)
        "ale_estimate": ale_centered,    # 中心化 ALE
        "lower_ci": lower,               # bootstrap 2.5% 分位 (主)
        "upper_ci": upper,               # bootstrap 97.5% 分位 (主)
        "n_in_bin": n_k.astype(int),
        "se_analytic": se_mid,           # 解析 SE (备注: ±1.96SE 见脚本说明)
    })
    out_path = os.path.join(cfg.TABLE_DIR, "ale_curve.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[写出] {out_path}")
    return df


# ================================================================== #
# SubTask 8.3  2D 联合部分依赖 (交互近似)
# ================================================================== #
def compute_interaction_2d(pipeline, features, X_train,
                           feat_a="log2_pah", feat_b="uhc_index",
                           n_bins=N_2D_BINS, out_name="interaction.csv"):
    """
    用 "部分依赖网格差分" 近似两特征交互 (2D ALE 思想的简化版):
      - 在 (feat_a, feat_b) 的 n_bins×n_bins 分位网格上, 逐格把两特征
        同时替换为该格取值 (其余特征保持样本真实值), 对全体解释样本
        调用 pipeline.predict 取均值 = 该格联合部分依赖 PD(a,b)。
      - 中心化: 减去全网格加权均值 (权重=网格频数), 得到 pred_effect。
      pred_effect 的**跨行/跨列变化不平行** 即反映交互 (R-06: 仅预测行为)。
    输出: pah_bin, cov_bin, pah_value, cov_value, pred_effect。
    """
    rng = np.random.RandomState(SEED)
    # 为控制耗时, 从训练集抽解释样本
    n_explain = min(N_EXPLAIN, len(X_train))
    idx = rng.choice(len(X_train), size=n_explain, replace=False)
    Xs = X_train.iloc[idx].reset_index(drop=True)

    qs = np.linspace(0.05, 0.95, n_bins)  # 避开极端分位, 稳健
    a_vals = np.quantile(X_train[feat_a].values, qs)
    b_vals = np.quantile(X_train[feat_b].values, qs)

    records = []
    pd_grid = np.zeros((n_bins, n_bins))
    for i, av in enumerate(a_vals):
        for j, bv in enumerate(b_vals):
            Xg = Xs.copy()
            Xg[feat_a] = av
            Xg[feat_b] = bv
            pd_grid[i, j] = pipeline.predict(Xg[features]).mean()

    # 中心化 (网格均值, 等权)
    center = pd_grid.mean()
    pd_centered = pd_grid - center

    for i, av in enumerate(a_vals):
        for j, bv in enumerate(b_vals):
            records.append({
                "pah_bin": i,
                "cov_bin": j,
                "pah_value": float(av),
                "cov_value": float(bv),
                "pred_effect": float(pd_centered[i, j]),
            })
    df = pd.DataFrame.from_records(records)
    out_path = os.path.join(cfg.TABLE_DIR, out_name)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[写出] {out_path}")

    # 交互强度摘要: 用 "去可加性残差" 度量
    #   PD(a,b) - [行均值 + 列均值 - 总均值] 的绝对值范围/标准差
    row_m = pd_centered.mean(axis=1, keepdims=True)
    col_m = pd_centered.mean(axis=0, keepdims=True)
    additive = row_m + col_m - pd_centered.mean()
    inter_resid = pd_centered - additive
    strength = {
        "resid_std": float(inter_resid.std()),
        "resid_absmax": float(np.abs(inter_resid).max()),
        "pd_range": float(pd_centered.max() - pd_centered.min()),
    }
    return df, strength


# ================================================================== #
# 主流程
# ================================================================== #
def main():
    print("=" * 70)
    print("Task 8 XAI — R-06: 以下解释仅描述模型预测行为, 不构成因果推断。")
    print("=" * 70)

    model_name, pipeline, features, target, X_train, y_train = load_best_model()

    # ---- 8.1 SHAP ----
    print("\n" + "-" * 70)
    print("[SubTask 8.1] SHAP 全局重要性")
    shap_df = compute_shap(model_name, pipeline, features, X_train)
    print("\nSHAP 全局重要性排序 (平均 |SHAP| 降序):")
    for r, row in enumerate(shap_df.itertuples(index=False), 1):
        print(f"  {r:>2}. {row.feature:<16} |SHAP|={row.shap_value:.5f} "
              f"(mean_val={row.mean_feature_value:.3f})")
    pah_rank = int(shap_df.index[shap_df["feature"] == "log2_pah"][0]) + 1
    print(f"  => 主暴露 log2_pah 全局重要性排名: 第 {pah_rank} / {len(features)} 位")

    # ---- 8.2 ALE ----
    print("\n" + "-" * 70)
    print("[SubTask 8.2] 主暴露 log2_pah 的 1D ALE 曲线")
    ale_df = compute_ale_1d(pipeline, features, X_train, feat="log2_pah")
    first, last = ale_df.iloc[0], ale_df.iloc[-1]
    print(f"  ALE 端点: 左端 grid={first.grid_point:.3f} -> "
          f"ale={first.ale_estimate:.5f}; "
          f"右端 grid={last.grid_point:.3f} -> ale={last.ale_estimate:.5f}")
    # 单调性判定
    vals = ale_df["ale_estimate"].values
    diffs = np.diff(vals)
    if np.all(diffs >= -1e-9):
        shape = "单调递增"
    elif np.all(diffs <= 1e-9):
        shape = "单调递减"
    else:
        n_up = int((diffs > 0).sum()); n_dn = int((diffs < 0).sum())
        trend = "总体递增" if vals[-1] > vals[0] else "总体递减"
        shape = f"非单调 ({trend}; 升段{n_up}/降段{n_dn})"
    print(f"  ALE 曲线形状判定: {shape}")

    # ---- 8.3 交互 ----
    print("\n" + "-" * 70)
    print("[SubTask 8.3] 交互 (2D 联合部分依赖近似)")
    uhc_df, uhc_strength = compute_interaction_2d(
        pipeline, features, X_train,
        feat_a="log2_pah", feat_b="uhc_index",
        out_name="interaction_pah_uhc.csv")
    pm_df, pm_strength = compute_interaction_2d(
        pipeline, features, X_train,
        feat_a="log2_pah", feat_b="pm25_lag10_15",
        out_name="interaction_pah_pm25.csv")
    print(f"  PAH×UHC   交互强度: 非可加残差 std={uhc_strength['resid_std']:.5f}, "
          f"|残差|max={uhc_strength['resid_absmax']:.5f}, "
          f"PD 幅度={uhc_strength['pd_range']:.5f}")
    print(f"  PAH×PM2.5 交互强度: 非可加残差 std={pm_strength['resid_std']:.5f}, "
          f"|残差|max={pm_strength['resid_absmax']:.5f}, "
          f"PD 幅度={pm_strength['pd_range']:.5f}")

    print("\n" + "=" * 70)
    print("完成: shap_values.csv / ale_curve.csv / "
          "interaction_pah_uhc.csv / interaction_pah_pm25.csv 已生成。")
    print("R-06 提醒: 上述均为模型预测解释, 非因果结论。")
    print("=" * 70)


if __name__ == "__main__":
    main()
