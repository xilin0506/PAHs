"""
download_worldbank.py — 从 World Bank 官方 API 下载协变量面板数据

项目代号: PAH_THYROID_2026
用途: 补齐分析指南 §1 的宏观协变量 (人均GDP-PPP恒定价 / 城市人口比例 / PM2.5)。
      UHC 指数来自 WHO 而非 WB, 本脚本不下载。

输出: output/worldbank_covariates.csv
  列: iso3, year, log_gdp_ppp(原值+日志), gdp_pcap_ppp, urban_pct, pm25

API 文档: https://datahelpdesk.worldbank.org/knowledgebase/articles/898581
无需 API key。数据以 ISO3 (id) 返回, 直接与现有面板 (iso3,year) 对齐。
"""
import os
import sys
import json
import time
import urllib.request
import urllib.error

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "derived", "covariates")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- 拉取范围: 覆盖暴露窗口(1990起)到主分析期末 ----
YEAR_START = 1990
YEAR_END = 2023

# ---- 指标: 严格对齐分析指南 §1 ----
INDICATORS = {
    "NY.GDP.PCAP.PP.KD": "gdp_pcap_ppp",   # 人均GDP (PPP, 2021恒定国际元)
    "SP.URB.TOTL.IN.ZS": "urban_pct",       # 城市人口占比 (%)
    "EN.ATM.PM25.MC.M3": "pm25",            # PM2.5 年均暴露 (μg/m3)
    "SH.PRV.SMOK":       "smoking_rate",    # 成人现用烟草流行率 (%)  [可选协变量]
    "SH.STA.OWAD.ZS":    "overweight_rate", # 成人超重率 (%)  [肥胖代理, 可选协变量]
}

API = "https://api.worldbank.org/v2/country/all/indicator/{ind}"
PER_PAGE = 20000  # 一次拿全, 避免分页


def fetch_indicator(ind_code: str, retries: int = 4) -> pd.DataFrame:
    url = (
        API.format(ind=ind_code)
        + f"?format=json&per_page={PER_PAGE}&date={YEAR_START}:{YEAR_END}"
    )
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            print(f"  [{ind_code}] 请求中 (尝试 {attempt}/{retries}) ...")
            req = urllib.request.Request(url, headers={"User-Agent": "pah-thyroid/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, list) or len(payload) < 2:
                raise ValueError(f"非预期响应结构: {str(payload)[:200]}")
            meta, rows = payload[0], payload[1]
            if rows is None:
                raise ValueError("返回数据为空 (rows=None)")
            recs = []
            for r in rows:
                cid = r.get("countryiso3code") or ""
                val = r.get("value")
                yr = r.get("date")
                if not cid or len(cid) != 3:
                    continue  # 跳过聚合区 (如 WLD, region 代码非标准ISO3)
                recs.append({
                    "iso3": cid,
                    "year": int(yr),
                    INDICATORS[ind_code]: (float(val) if val is not None else np.nan),
                })
            df = pd.DataFrame(recs)
            print(f"  [{ind_code}] 抓取 {len(df)} 行, {df['iso3'].nunique()} 国 "
                  f"(总记录 {meta.get('total')})")
            return df
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            print(f"  [{ind_code}] 失败: {e}; 2s 后重试...")
            time.sleep(2)
    raise RuntimeError(f"指标 {ind_code} 多次重试后仍失败: {last_err}")


def main():
    print(f"从 World Bank API 下载协变量 ({YEAR_START}-{YEAR_END}) ...")
    merged = None
    for ind_code in INDICATORS:
        df = fetch_indicator(ind_code)
        merged = df if merged is None else merged.merge(df, on=["iso3", "year"], how="outer")

    merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)

    # 变换: log_gdp (自然对数, 分析指南 Step 3)
    merged["log_gdp"] = np.log(merged["gdp_pcap_ppp"] + 1e-6)

    out_path = os.path.join(OUTPUT_DIR, "worldbank_covariates.csv")
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n===== 汇总 =====")
    print(f"输出: {out_path}")
    print(f"总行数: {len(merged)}  国家数: {merged['iso3'].nunique()}  "
          f"年份: {merged['year'].min()}-{merged['year'].max()}")
    for col in ["gdp_pcap_ppp", "urban_pct", "pm25", "smoking_rate", "overweight_rate"]:
        if col in merged.columns:
            cov = merged[col].notna().mean() * 100
            print(f"  {col:16s} 非缺失覆盖率: {cov:5.1f}%")


if __name__ == "__main__":
    main()
