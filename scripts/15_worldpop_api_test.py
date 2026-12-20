"""
15_worldpop_api_test.py — WorldPop 公开 REST API 真实人口数据下载测试 (暂缓项 SEN-12 排查)

项目代号: PAH_THYROID_2026

背景:
    当前人口加权使用退化的"均匀陆地近似" (output/population/population_uniform_approx.nc),
    并非真实人口。真实人口网格被列为暂缓项 (SEN-12)。之前的 10_download_population.py
    只尝试了 SEDAC / GHSL 的直链 (需认证或体积过大) 与 WorldPop 全球 1km 直链 (~870MB, 太大),
    未走 WorldPop 的官方 REST API。

    本脚本专门测试 WorldPop 公开 REST API 是否可用, 并下载**小体积真实数据**验证:
      REST 根:  https://www.worldpop.org/rest/data
      产品树:   /pop/{alias}   (alias 见下)
      详情/文件: 每条记录含 files=[...] 直链 (data.worldpop.org)

    目标: 证明"真实人口数据可经 API 获取", 为把暂缓项升级为真实人口加权铺路。

测试的三类产品:
    A) wpic1km  —— 单国 1km (Unconstrained individual countries 2000-2020)
                   小国文件仅 0.01~1 MB, 适合做**真实数据下载测试** (本脚本默认下载)。
    B) wpgp1km  —— 全球 1km 镶嵌图 (Unconstrained global mosaics 2000-2020)
                   单文件 ~870MB (2020), 太大, 默认只做 HEAD 探测不下载;
                   但服务器支持 HTTP Range (Accept-Ranges: bytes), 记录以备后续按需分块/远程读取。
    C) G2_MOS_POP_R25A_1km —— 最新 R2025A 全球 1km 镶嵌图 (2015-2030), 备选探测。

输出目录: output/population/worldpop_test/
    - <iso3>_ppp_<year>_1km_*.tif|.zip   下载到的真实小国人口栅格 (测试样本)
    - API_TEST_REPORT.txt                 测试报告 (API 可达性 / 各产品 URL 与体积 / 下载结果 / 升级建议)

运行:
    C:\\Users\\admin\\anaconda3\\python.exe scripts/15_worldpop_api_test.py
    # 可选参数:
    #   --year 2020            指定年份 (默认 2020)
    #   --iso3 LUX,SGP,FJI     指定测试小国 ISO3 (逗号分隔; 默认 LUX,SGP,VUT)
    #   --max-mb 20            单文件下载体积上限 MB (默认 20; 超过只探测不下载)
    #   --probe-global         额外 HEAD 探测全球 1km 镶嵌图体积 (不下载)

注意:
    - 仅使用标准库 (urllib), 不新增依赖。
    - 沙箱内网络可能受限; 若失败请在放开网络的环境重试。
    - WorldPop 数据 CC-BY 4.0, 使用需引用 (见报告)。
"""
import os
import ssl
import sys
import json
import time
import argparse
import importlib.util
import urllib.request
import urllib.error

# ---- 加载 00_config.py (数字开头模块名不能直接 import) ----
_CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "00_config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

POP_DIR = os.path.join(cfg.OUTPUT_DIR, "population")
TEST_DIR = os.path.join(POP_DIR, "worldpop_test")
REPORT_TXT = os.path.join(TEST_DIR, "API_TEST_REPORT.txt")

# WorldPop REST 根 (两个镜像; www 与 hub 内容一致, 依次回退)
REST_ROOTS = [
    "https://www.worldpop.org/rest/data",
    "https://hub.worldpop.org/rest/data",
]

_UA = {"User-Agent": "Mozilla/5.0 (research; pah-thyroid worldpop-api-test)"}
_TIMEOUT = 45

# 部分环境 TLS 校验异常; 放宽以完成可达性测试 (仅测试用途)。
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE


def _get_json(url):
    """GET 并解析 JSON。失败抛异常。"""
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT, context=_SSL_CTX) as r:
        return json.loads(r.read())


def _head(url):
    """HEAD 探测: 返回 (ok, status, content_length_or_None, accept_ranges, msg)。"""
    try:
        req = urllib.request.Request(url, headers=_UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=_TIMEOUT, context=_SSL_CTX) as r:
            cl = r.headers.get("Content-Length")
            cl = int(cl) if cl and cl.isdigit() else None
            return True, r.status, cl, r.headers.get("Accept-Ranges"), "ok"
    except urllib.error.HTTPError as e:
        return False, e.code, None, None, f"HTTPError {e.code}"
    except Exception as e:
        return False, None, None, None, f"{type(e).__name__}: {e}"


def _download(url, dest, max_bytes):
    """GET 下载到 dest, 超过 max_bytes 中止。返回实际字节数。"""
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=_TIMEOUT, context=_SSL_CTX) as resp, \
            open(dest, "wb") as fh:
        total = 0
        while True:
            chunk = resp.read(1 << 20)  # 1 MB
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"下载体积超过上限 {max_bytes} 字节, 中止")
    return total


def _mb(n):
    return f"{n/1e6:.2f} MB" if n is not None else "未知大小"


def find_rest_root(log):
    """依次尝试 REST 根, 返回第一个可达的; 全不可达返回 None。"""
    for root in REST_ROOTS:
        try:
            d = _get_json(root)
            n = len(d.get("data", []))
            log(f"[REST 根可达] {root}  (顶层数据集 {n} 类)")
            return root
        except Exception as e:
            log(f"[REST 根不可达] {root}  -> {type(e).__name__}: {e}")
    return None


def entry_file_url(root, alias, year, iso3=None):
    """在某产品 alias 下, 取指定年份 (可选 iso3) 记录的第一个文件直链与元信息。

    返回 dict: {id, title, popyear, url, filename} 或 None。
    """
    url = f"{root}/pop/{alias}"
    if iso3:
        url += f"?iso3={iso3}"
    d = _get_json(url)
    items = d.get("data", [])
    # 匹配年份
    cands = [x for x in items if str(x.get("popyear")) == str(year)]
    if not cands:
        return None
    rec = cands[0]
    files = rec.get("files") or []
    if not files:
        # 单国树需要再查 id 详情
        det = _get_json(f"{root}/pop/{alias}?id={rec['id']}")
        dd = det.get("data")
        rec = (dd[0] if isinstance(dd, list) and dd else dd) or rec
        files = rec.get("files") or []
    if not files:
        return None
    u = files[0]
    return {
        "id": rec.get("id"),
        "title": rec.get("title"),
        "popyear": rec.get("popyear"),
        "url": u,
        "filename": u.rsplit("/", 1)[-1],
    }


def main():
    ap = argparse.ArgumentParser(description="WorldPop REST API 真实人口下载测试")
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--iso3", default="LUX,SGP,VUT",
                    help="测试小国 ISO3, 逗号分隔")
    ap.add_argument("--max-mb", type=float, default=20.0,
                    help="单文件下载体积上限 (MB); 超过只探测不下载")
    ap.add_argument("--probe-global", action="store_true",
                    help="额外 HEAD 探测全球 1km 镶嵌图 (wpgp1km) 体积, 不下载")
    args = ap.parse_args()

    os.makedirs(TEST_DIR, exist_ok=True)
    max_bytes = int(args.max_mb * 1e6)
    iso3_list = [s.strip().upper() for s in args.iso3.split(",") if s.strip()]

    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=" * 68)
    log("WorldPop 公开 REST API 真实人口数据下载测试")
    log(f"时间(UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    log(f"目标年份 : {args.year}   测试小国: {iso3_list}   下载上限: {args.max_mb} MB")
    log("=" * 68)

    # ---- 1) REST 根可达性 ----
    root = find_rest_root(log)
    if not root:
        log("\n[结论] WorldPop REST API 完全不可达 (可能网络受限/需在放开网络环境重试)。")
        log("       暂缓项维持: 继续使用退化均匀近似人口网格。")
        _write_report(lines)
        return 1

    downloaded = []   # 成功下载的真实小国样本

    # ---- 2) 单国 1km (wpic1km): 下载小体积真实数据样本 ----
    log("\n--- A) 单国 1km 真实人口 (wpic1km): 下载测试 ---")
    for iso in iso3_list:
        try:
            info = entry_file_url(root, "wpic1km", args.year, iso3=iso)
        except Exception as e:
            log(f"  [{iso}] 查询失败: {type(e).__name__}: {e}")
            continue
        if not info:
            log(f"  [{iso}] 无 {args.year} 年记录, 跳过。")
            continue
        ok, status, clen, ar, msg = _head(info["url"])
        log(f"  [{iso}] {info['filename']}  size={_mb(clen)}  (HEAD ok={ok} {msg})")
        if not ok:
            continue
        if clen is not None and clen > max_bytes:
            log(f"        体积超过上限 {args.max_mb} MB, 只探测不下载。")
            continue
        dest = os.path.join(TEST_DIR, info["filename"])
        try:
            got = _download(info["url"], dest, max_bytes)
            log(f"        下载成功 -> {dest}  ({_mb(got)})")
            downloaded.append({"iso3": iso, "path": dest, "bytes": got,
                               "url": info["url"]})
        except Exception as e:
            log(f"        下载失败: {e}")
            if os.path.isfile(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass

    # ---- 3) 全球 1km 镶嵌图: 只 HEAD 探测 (体积大, 记录 Range 支持) ----
    log("\n--- B) 全球 1km 镶嵌图 (wpgp1km / G2_MOS_POP_R25A_1km): HEAD 探测 ---")
    for alias in ["wpgp1km", "G2_MOS_POP_R25A_1km"]:
        try:
            info = entry_file_url(root, alias, args.year)
        except Exception as e:
            log(f"  [{alias}] 查询失败: {type(e).__name__}: {e}")
            continue
        if not info:
            log(f"  [{alias}] 无 {args.year} 年记录 (该产品年份范围可能不同), 跳过。")
            continue
        ok, status, clen, ar, msg = _head(info["url"])
        log(f"  [{alias}] {info['filename']}")
        log(f"        URL : {info['url']}")
        log(f"        size={_mb(clen)}  Accept-Ranges={ar}  (HEAD ok={ok} {msg})")
        if args.probe_global and ok and clen and clen > max_bytes:
            log(f"        (体积 {_mb(clen)} 超过上限, 全量下载需手动放开; 支持 Range 可分块/远程读取)")

    # ---- 4) 结论与升级建议 ----
    log("\n" + "=" * 68)
    if downloaded:
        log(f"[结论] WorldPop REST API 可用 [OK]  成功下载 {len(downloaded)} 个真实小国 1km 样本。")
        log("       => 真实人口数据可经 API 获取, 暂缓项 (SEN-12) 具备升级条件。")
        log("\n[升级路径建议]")
        log("  · 小规模验证: 已下载的单国 1km 样本可用于对个别国家核验人口加权口径。")
        log("  · 全球加权(推荐): 下载 wpgp1km 全球 1km 镶嵌图 (~870MB/年), 用 rasterio/xarray")
        log("    重采样(求和)到 0.1° 排放网格, 生成真实 output/population/population.nc。")
        log("    生成后 cfg.population_nc_path() 会自动优先真实文件, 01_exposure_country.py")
        log("    的 pop_weight_flag 将从 degraded_uniform 变为 real, 无需改其它代码。")
        log("  · 服务器支持 HTTP Range (见上), 也可不落地整文件而用 COG 远程窗口读取。")
        rc = 0
    else:
        log("[结论] REST API 可达, 但未成功下载任何小国样本 (可能网络中断/体积过滤)。")
        log("       可增大 --max-mb 或更换 --iso3 重试; 暂缓项暂维持退化近似。")
        rc = 2
    log("\n[数据引用 (CC-BY 4.0)] WorldPop (www.worldpop.org - University of Southampton). "
        "Global High Resolution Population Denominators Project.")
    log("=" * 68)

    _write_report(lines, downloaded)
    return rc


def _write_report(lines, downloaded=None):
    os.makedirs(TEST_DIR, exist_ok=True)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        if downloaded:
            f.write("\n下载样本清单:\n")
            for d in downloaded:
                f.write(f"  {d['iso3']}: {d['path']} ({d['bytes']/1e6:.2f} MB)\n")
                f.write(f"     {d['url']}\n")
    print(f"\n报告已写入: {REPORT_TXT}")


if __name__ == "__main__":
    sys.exit(main())
