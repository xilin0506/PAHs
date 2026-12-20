"""
14_manifest.py — 交付物清单与最终面板 (分析指南 §8; SubTask 10.2 + 10.3)

产物:
  1. output/data/panel_final.parquet  (退化时 panel_final.csv)  — SubTask 10.2
  2. output/manifest.yml               — SubTask 10.3
     记录 project / 生成时间 / 种子 / 环境 / 硬约束落实 / 主暴露口径 /
     关键产物 SHA256 / 暂缓项。
"""
import os
import sys
import glob
import hashlib
import importlib.util
import platform
from datetime import datetime, timezone

_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)


# ----------------------------------------------------------------------------
# SubTask 10.2 — panel_final.parquet
# ----------------------------------------------------------------------------
def build_panel_final():
    """读 panel_covariates.csv 存为 parquet; 引擎不可用则退化 csv。

    返回 (path, engine_note)。
    """
    import pandas as pd

    data_dir = os.path.join(cfg.OUTPUT_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)

    src = os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv")
    df = pd.read_csv(src)

    parquet_path = os.path.join(data_dir, "panel_final.parquet")
    for engine in ("pyarrow", "fastparquet"):
        try:
            df.to_parquet(parquet_path, engine=engine, index=False)
            print(f"Saved: {parquet_path} (engine={engine}, rows={len(df)})")
            return parquet_path, f"parquet ({engine})"
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] parquet engine {engine} failed: {exc}")

    # 退化: 存 csv
    csv_path = os.path.join(data_dir, "panel_final.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DEGRADED] Saved: {csv_path} (parquet engine unavailable)")
    return csv_path, "csv (parquet engine unavailable — degraded)"


# ----------------------------------------------------------------------------
# SubTask 10.3 — manifest.yml
# ----------------------------------------------------------------------------
def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _pkg_version(name, import_name=None):
    try:
        mod = importlib.import_module(import_name or name)
        return getattr(mod, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return "not_installed"


def _collect_environment():
    pkgs = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("shap", "shap"),
        ("statsmodels", "statsmodels"),
        ("linearmodels", "linearmodels"),
        ("xarray", "xarray"),
    ]
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: _pkg_version(name, imp) for name, imp in pkgs},
    }
    return env


def _collect_key_files(panel_final_path):
    """对关键产物计算 SHA256, 返回 [{path, sha256, bytes}]。"""
    targets = [
        os.path.join(cfg.OUTPUT_DIR, "country_exposure.csv"),
        os.path.join(cfg.OUTPUT_DIR, "panel_covariates.csv"),
        os.path.join(cfg.OUTPUT_DIR, "asmr_country.csv"),
        os.path.join(cfg.OUTPUT_DIR, "daly_rate_country.csv"),
        panel_final_path,
        os.path.join(cfg.TABLE_DIR, "ml_best_model.txt"),
    ]
    targets += sorted(glob.glob(os.path.join(cfg.TABLE_DIR, "*.csv")))

    entries = []
    seen = set()
    for p in targets:
        ap = os.path.abspath(p)
        if ap in seen or not os.path.isfile(ap):
            continue
        seen.add(ap)
        entries.append({
            "path": os.path.relpath(ap, cfg.BASE_DIR).replace(os.sep, "/"),
            "sha256": _sha256(ap),
            "bytes": os.path.getsize(ap),
        })
    return entries


def build_manifest(panel_final_path, panel_engine_note):
    manifest = {
        "project": "PAH_THYROID_2026",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": cfg.SEED,
        "environment": _collect_environment(),
        "hard_constraints": {
            "R-01": "固定全局随机种子 (cfg.SEED=%d); 所有模型 random_state=SEED。" % cfg.SEED,
            "R-02": "交叉验证按国家分组 (GroupKFold/LeaveOneGroupOut), 绝不随机行拆分。",
            "R-03": "防数据泄漏: StandardScaler+estimator 封装为 sklearn Pipeline, "
                    "scaler 仅在各训练折 fit。",
            "R-04": "时间外验证: train year<=%d, test year>=%d。" % (
                cfg.TIME_SPLIT_TRAIN_MAX, cfg.TIME_SPLIT_TEST_MIN),
            "R-05": "特征白名单/黑名单: %s 绝不进入特征 (代码内 assert 校验)。" % (
                cfg.ML_FEATURE_BLACKLIST,),
            "R-06": "结果全部落盘; 最佳模型对象与训练数据缓存供 XAI (Task 8) 复用。",
        },
        "main_exposure": {
            "definition": "PW_BaP_eq (population-weighted toxic-equivalent, lag10_15)",
            "population_weight": "real (NE + GeoNames downscaled)",
            "note": "四种 PAHs (BaP/BbF/BkF/IcdP) 按 TEF (Nisbet & LaGoy 1992) 加权; "
                    "人口加权为真实人口网格 (Natural Earth 国界 + GeoNames 城市人口 "
                    "降尺度至 0.1 度, 保证各国总人口守恒; 见 SOURCE.txt)。",
        },
        "panel_final": {
            "path": os.path.relpath(panel_final_path, cfg.BASE_DIR).replace(os.sep, "/"),
            "format": panel_engine_note,
        },
        "key_files": _collect_key_files(panel_final_path),
        "sensitivity": {
            "SEN-03": "结局替代 (GBD 2023 Deaths->ASMR / DALYs->DALY rate, 分性别) 已执行; 见 tables/forest_plot_data.csv 与 asmr_country.csv / daly_rate_country.csv。",
            "SEN-11": "GLOBOCAN 2022 甲状腺癌 ASR 交叉验证已执行; 见 tables/globocan_cross_validation.csv 与 figures/Figure7_globocan_vs_gbd.png。",
        },
        "deferred_items": [],
    }
    return manifest


def _manual_yaml_dump(obj, indent=0):
    """无 pyyaml 时的极简 YAML 序列化 (dict/list/标量)。"""
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{k}:")
                lines.append(_manual_yaml_dump(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                # 内联首键, 其余缩进
                first = True
                for k, v in item.items():
                    prefix = f"{pad}- " if first else f"{pad}  "
                    lines.append(f"{prefix}{k}: {_scalar(v)}")
                    first = False
            else:
                lines.append(f"{pad}- {_scalar(item)}")
    else:
        lines.append(f"{pad}{_scalar(obj)}")
    return "\n".join(lines)


def _scalar(v):
    if v is None:
        return "null"
    s = str(v)
    if any(c in s for c in ":#\n") or s.strip() != s:
        return '"%s"' % s.replace('"', '\\"')
    return s


def write_manifest(manifest):
    out = os.path.join(cfg.OUTPUT_DIR, "manifest.yml")
    try:
        import yaml
        with open(out, "w", encoding="utf-8") as fh:
            yaml.safe_dump(manifest, fh, allow_unicode=True, sort_keys=False,
                           default_flow_style=False)
        note = "pyyaml"
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] pyyaml unavailable ({exc}); writing manual YAML.")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(_manual_yaml_dump(manifest) + "\n")
        note = "manual"
    print(f"Saved: {out} (writer={note})")
    return out


def main():
    cfg.ensure_dirs()
    panel_final_path, engine_note = build_panel_final()
    manifest = build_manifest(panel_final_path, engine_note)
    write_manifest(manifest)

    # 简要摘要
    print("\n--- manifest summary ---")
    print(f"project        : {manifest['project']}")
    print(f"generated_utc  : {manifest['generated_utc']}")
    print(f"seed           : {manifest['seed']}")
    print(f"python         : {manifest['environment']['python']}")
    print(f"key_files      : {len(manifest['key_files'])}")
    print(f"deferred_items : {len(manifest['deferred_items'])}")
    print(f"panel_final    : {manifest['panel_final']['path']} "
          f"({manifest['panel_final']['format']})")


if __name__ == "__main__":
    main()
