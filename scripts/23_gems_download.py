"""
23_gems_download.py — 从 GEMS 下载 40 种 PAH 国家级 CSV 并解压

机制 (GEMS 新版下载接口):
  POST https://gems.sustech.edu.cn/cms/file/v2/downloadZip
  认证: accesstoken (JWT) header + Cookie (cms_token 等) + x-device-id
  请求体: {"database": "2", "fileId": ["<文件id>", ...]}
  返回: 打包 zip

文件 id 与 (化合物, 年份) 的对应关系从 download_files.sh 解析:
  - 前 1680 行: /file/download/gems/country/PAHs/{Compound}/GEMS_{Compound}_{year}.csv  (有序, 直链已 404)
  - 最后一行:  /cms/file/wget/record?...&ids=id1,id2,...  (有序, 与上面一一对应)

用法:
  python 23_gems_download.py --test [fileId]   # 只下载单个/指定 fileId, 打印 zip 内容与 CSV 表头
  python 23_gems_download.py                   # 分批下载全部 1680 个文件并解压
"""
import os
import re
import sys
import time
import glob
import zipfile

import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOAD_SH = os.path.join(BASE_DIR, "download_files.sh")
OUT_DIR = os.path.join(BASE_DIR, "output", "gems")
ZIP_DIR = os.path.join(OUT_DIR, "zips")
CSV_DIR = os.path.join(OUT_DIR, "csv")

BASE_URL = "https://gems.sustech.edu.cn"
DOWNLOAD_URL = BASE_URL + "/cms/file/v2/downloadZip"
DATABASE = "2"
BATCH = 50

# ---- 登录凭证 (分享版已脱敏: 请从 GEMS 官网登录后, 在浏览器 Network 面板
#      复制 cURL 请求中的 accesstoken / x-device-id / Cookie 自行填入) ----
ACCESS_TOKEN = "<YOUR_ACCESS_TOKEN>"
DEVICE_ID = "<YOUR_DEVICE_ID>"
COOKIE = "<YOUR_COOKIE>"

HEADERS = {
    "accept": "application/json, text/plain, */*",
    "accesstoken": ACCESS_TOKEN,
    "content-type": "application/json; application/octet-stream",
    "x-device-id": DEVICE_ID,
    "origin": BASE_URL,
    "referer": BASE_URL + "/data/download?id=2",
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Cookie": COOKIE,
}


def parse_download_sh():
    """解析 download_files.sh, 返回 (文件 id 列表, (compound, year) 列表), 两者按序一一对应。"""
    txt = open(DOWNLOAD_SH, encoding="utf-8").read()
    # 有序提取 (compound, year); 每个 URL 在 echo 行与 download_files 行各出现一次, 需去重
    raw_pairs = re.findall(r"country/PAHs/([^/]+)/GEMS_[^_]+_(\d{4})\.csv", txt)
    seen = set()
    pairs = []
    for p in raw_pairs:
        if p not in seen:
            seen.add(p)
            pairs.append(p)
    m = re.search(r"ids=([0-9,]+)", txt)
    ids = m.group(1).split(",") if m else []

    print(f"[parse] raw entries = {len(raw_pairs)}, unique = {len(pairs)}")
    print(f"[parse] file ids    = {len(ids)}")
    if len(pairs) != len(ids):
        print("[parse] WARNING: 数量不一致, 无法按序映射!")
    return ids, pairs


def download_zip(file_ids, out_zip):
    payload = {"database": DATABASE, "fileId": list(file_ids)}
    with requests.post(DOWNLOAD_URL, json=payload, headers=HEADERS,
                       stream=True, timeout=300) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        with open(out_zip, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return out_zip


def _print_zip_entries(zip_path, head_n=20):
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        print(f"[zip] {len(names)} entries, first {head_n}:")
        for n in names[:head_n]:
            print("   ", n)
        if names and names[0].lower().endswith(".csv"):
            with z.open(names[0]) as fh:
                head = fh.read(600).decode("utf-8", errors="replace")
            print(f"[csv] --- {names[0]} head ---")
            print(head)


def main():
    ids, pairs = parse_download_sh()
    os.makedirs(ZIP_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    if "--test" in sys.argv:
        i = sys.argv.index("--test")
        fid = sys.argv[i + 1] if len(sys.argv) > i + 1 else ids[0]
        fid = [fid]
        print(f"[test] downloading fileId={fid}")
        z = download_zip(fid, os.path.join(ZIP_DIR, "test.zip"))
        _print_zip_entries(z)
        return

    total_batches = (len(ids) + BATCH - 1) // BATCH
    print(f"[run] {len(ids)} files, batch={BATCH}, total_batches={total_batches}")
    for bi in range(total_batches):
        chunk = ids[bi * BATCH:(bi + 1) * BATCH]
        out_zip = os.path.join(ZIP_DIR, f"gems_{bi * BATCH:04d}_{bi * BATCH + len(chunk):04d}.zip")
        ok = False
        for attempt in range(1, 6):
            try:
                download_zip(chunk, out_zip)
                ok = True
                break
            except Exception as e:
                wait = 3 * attempt
                print(f"[retry] batch {bi} attempt {attempt} failed: {e}; sleep {wait}s")
                time.sleep(wait)
        if not ok:
            print(f"[skip] batch {bi} failed after retries, continue")
            continue
        with zipfile.ZipFile(out_zip) as z:
            z.extractall(CSV_DIR)
        print(f"[ok] batch {bi + 1}/{total_batches}: {len(chunk)} files extracted")
        time.sleep(1.5)

    csvs = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    print(f"[done] total csv files = {len(csvs)} (expect 1680)")


if __name__ == "__main__":
    main()
