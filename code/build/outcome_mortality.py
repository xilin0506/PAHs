"""
outcome_mortality.py — GBD 2023 甲状腺癌死亡率(Deaths)/DALY -> ISO3 长表

读取用户手动下载的 GBD Deaths / DALYs 分性别文件, 转成与 asir_country.csv 同构的长表,
用于 SEN-03 结局替代敏感性。

输入 (GBD 甲状腺癌, 年龄标准化, 率 Rate, 分性别):
  IHME-GBD_2023_DATA-371886f2-1/...csv  Deaths  Male
  IHME-GBD_2023_DATA-333f68ba-1/...csv  Deaths  Female
  IHME-GBD_2023_DATA-1638738b-1/...csv  DALYs   Male
  IHME-GBD_2023_DATA-c2a7d668-1/...csv  DALYs   Female
ISO3 映射: 复用 outcome_asir.py 的中文国名 CN2ISO3 (location_id 在不同 measure 间一致)。

输出:
  output/asmr_country.csv  列: iso3, year, sex, asmr      (死亡率, 每10万)
  output/daly_country.csv  列: iso3, year, sex, daly_rate (DALY 率, 每10万)
"""
import os
import importlib.util

import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

# 复用 outcome_asir.py 的 CN2ISO3
_asir_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outcome_asir.py")
_spec2 = importlib.util.spec_from_file_location("_asir_mod", _asir_path)
_asir_mod = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_asir_mod)
CN2ISO3 = _asir_mod.CN2ISO3

BASE = cfg.BASE_DIR
# GBD 甲状腺癌 Deaths / DALYs 分性别文件 (手动下载)
GBD_FILES = {
    ("death", "male"):   os.path.join(cfg.RAW_DIR, "ihme", "deaths", "male",
                                       "IHME-GBD_2023_DATA-371886f2-1.csv"),
    ("death", "female"): os.path.join(cfg.RAW_DIR, "ihme", "deaths", "female",
                                       "IHME-GBD_2023_DATA-333f68ba-1.csv"),
    ("daly", "male"):    os.path.join(cfg.RAW_DIR, "ihme", "daly", "male",
                                       "IHME-GBD_2023_DATA-1638738b-1.csv"),
    ("daly", "female"):  os.path.join(cfg.RAW_DIR, "ihme", "daly", "female",
                                       "IHME-GBD_2023_DATA-c2a7d668-1.csv"),
}

SEX_ID_MAP = {1: "male", 2: "female"}


def load_location_iso3_map():
    """从中文发病率文件 (location_id + location_name) 提取 location_id -> iso3。"""
    df = pd.read_csv(cfg.IHME_CSV, usecols=["location_id", "location_name"])
    df["iso3"] = df["location_name"].map(CN2ISO3)
    df = df.dropna(subset=["iso3"]).drop_duplicates("location_id")
    return dict(zip(df["location_id"], df["iso3"]))


def _read_gbd(path, loc_iso3):
    df = pd.read_csv(path)
    # 保险过滤 (下载参数已对, 但防止混入异常)
    df = df[
        (df["cause_name"] == "Thyroid cancer")
        & (df["age_name"] == "Age-standardized")
        & (df["metric_name"] == "Rate")
    ].copy()
    df["iso3"] = df["location_id"].map(loc_iso3)
    df = df.dropna(subset=["iso3"])
    df["sex"] = df["sex_id"].map(SEX_ID_MAP)
    df = df[df["year"].between(min(cfg.ANALYSIS_YEARS), max(cfg.ANALYSIS_YEARS))]
    return df[["iso3", "year", "sex", "val"]]


def main():
    cfg.ensure_dirs()
    loc_iso3 = load_location_iso3_map()
    print(f"location_id -> iso3 映射: {len(loc_iso3)} 个国家/地区")

    for outcome, out_col in [("death", "asmr"), ("daly", "daly_rate")]:
        parts = []
        for sex in ("male", "female"):
            path = GBD_FILES[(outcome, sex)]
            if not os.path.isfile(path):
                print(f"[WARN] 缺少文件: {path}")
                continue
            d = _read_gbd(path, loc_iso3)
            print(f"  {outcome} {sex}: {len(d)} 行, {d['iso3'].nunique()} 国, "
                  f"{d['sex'].nunique()} 性别")
            parts.append(d)
        if not parts:
            print(f"[WARN] {outcome} 无数据, 跳过")
            continue
        out = pd.concat(parts, ignore_index=True).rename(columns={"val": out_col})
        out = out.sort_values(["iso3", "year", "sex"]).reset_index(drop=True)
        out_path = os.path.join(cfg.OUTCOME_DIR, f"{out_col}_country.csv")
        out.to_csv(out_path, index=False)
        print(f"Saved: {out_path}  ({len(out)} 行, {out['iso3'].nunique()} 国, "
              f"sex={out['sex'].value_counts().to_dict()})")

        # 抽查
        chk = out[(out["iso3"] == "CHN") & (out["year"] == 2020)]
        for _, r in chk.iterrows():
            print(f"  CHN 2020 {r['sex']}: {out_col}={r[out_col]:.3f} /100k")


if __name__ == "__main__":
    main()
