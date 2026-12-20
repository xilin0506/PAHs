"""
download_uhc.py — 从 WHO GHO API 下载 UHC 服务覆盖指数

项目代号: PAH_THYROID_2026
指标: UHC_INDEX_REPORTED (Universal Health Coverage service coverage index, 0-100)
  - WHO 仅在个别年份测量 (2000/2005/2010/2015/2017/2019/2021 等), 属稀疏数据。
  - 返回 SpatialDim=ISO3, TimeDim=year, NumericValue=值。

API: https://ghoapi.azureedge.net/api/UHC_INDEX_REPORTED  (OData, 无需 key)
输出: output/who_uhc.csv  列: iso3, year, uhc_index
"""
import os
import json
import time
import urllib.request
import urllib.error

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "derived", "covariates")
os.makedirs(OUTPUT_DIR, exist_ok=True)

URL = "https://ghoapi.azureedge.net/api/UHC_INDEX_REPORTED"


def fetch(retries: int = 4) -> pd.DataFrame:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            print(f"  请求 WHO GHO UHC (尝试 {attempt}/{retries}) ...")
            req = urllib.request.Request(URL, headers={"User-Agent": "pah-thyroid/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            rows = payload.get("value", [])
            recs = []
            for r in rows:
                if r.get("SpatialDimType") != "COUNTRY":
                    continue  # 跳过区域/全球聚合
                iso3 = r.get("SpatialDim")
                yr = r.get("TimeDim")
                val = r.get("NumericValue")
                if not iso3 or len(iso3) != 3 or yr is None or val is None:
                    continue
                recs.append({"iso3": iso3, "year": int(yr), "uhc_index": float(val)})
            df = pd.DataFrame(recs).drop_duplicates(["iso3", "year"])
            print(f"  抓取 {len(df)} 行, {df['iso3'].nunique()} 国, "
                  f"年份 {df['year'].min()}-{df['year'].max()}")
            return df
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            print(f"  失败: {e}; 2s 后重试...")
            time.sleep(2)
    raise RuntimeError(f"WHO UHC 下载多次重试后仍失败: {last_err}")


def main():
    print("从 WHO GHO API 下载 UHC 服务覆盖指数 ...")
    df = fetch().sort_values(["iso3", "year"]).reset_index(drop=True)
    out_path = os.path.join(OUTPUT_DIR, "who_uhc.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n输出: {out_path}")
    print(f"测量年份分布: {sorted(df['year'].unique())}")


if __name__ == "__main__":
    main()
