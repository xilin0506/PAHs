"""
19_gco_who_probe.py — 实测 GBD 替代数据源可达性

背景: GBD (IHME 全系) 在沙箱内 SSL/防火墙阻断, 无法下载 Deaths/DALY。
本脚本探测替代方向:
  A. IARC / GLOBOCAN / CI5 网络可达性
  B. WHO GHO (Azure CDN, 已知可达) 全量指标列表中, 是否存在甲状腺癌/癌症死亡率指标

输出: output/gco_who_probe.txt
"""
import os
import time
import re

import requests

_UA = {"User-Agent": "pah-thyroid/1.0 (research; GBD alternative source probe)"}
TIMEOUT = 25

HOSTS = [
    ("GLOBOCAN 主站", "https://gco.iarc.fr/today/"),
    ("GLOBOCAN (WHO 域名)", "https://gco.iarc.who.int/today/"),
    ("CI5 癌症登记", "https://ci5.iarc.fr/"),
    ("基线(清华PyPI)", "https://pypi.tuna.tsinghua.edu.cn/simple/"),
]

WHO_INDICATOR_URL = "https://ghoapi.azureedge.net/api/Indicator"
KEYWORDS = re.compile(r"thyroid|ancer|mortal|neoplasm|malignant", re.I)


def _probe_host(url):
    try:
        r = requests.get(url, headers=_UA, timeout=TIMEOUT, stream=True)
        code = r.status_code
        try:
            next(r.iter_content(1), None)
        except Exception:
            pass
        r.close()
        if code in (401, 403):
            return "AUTH", f"HTTP {code} (需认证)"
        if code < 400:
            return "OK", f"HTTP {code} (可达)"
        return "BLOCKED", f"HTTP {code}"
    except requests.exceptions.SSLError:
        return "BLOCKED", "SSL 错误"
    except requests.exceptions.ConnectTimeout:
        return "BLOCKED", "连接超时"
    except requests.exceptions.ReadTimeout:
        return "BLOCKED", "读取超时"
    except requests.exceptions.ConnectionError as e:
        return "BLOCKED", f"连接错误 ({str(e)[:100]})"
    except Exception as e:
        return "BLOCKED", f"{type(e).__name__}: {str(e)[:120]}"


def _who_indicator_hits():
    """拉全量 WHO GHO 指标列表, 本地过滤甲状腺癌/癌症死亡率相关指标。"""
    r = requests.get(WHO_INDICATOR_URL, headers=_UA, timeout=120)
    r.raise_for_status()
    value = r.json().get("value", [])
    hits = []
    for v in value:
        code = v.get("IndicatorCode", "")
        name = v.get("IndicatorName", "")
        if KEYWORDS.search(name):
            hits.append((code, name))
    return len(value), hits


def main():
    lines = ["GBD 替代数据源探测", f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]

    print("== A. IARC / GLOBOCAN / CI5 网络可达性 ==")
    lines.append("== A. IARC / GLOBOCAN / CI5 网络可达性 ==")
    for label, url in HOSTS:
        status, detail = _probe_host(url)
        tag = {"OK": "[OK]      ", "AUTH": "[AUTH]    ", "BLOCKED": "[BLOCKED] "}[status]
        print(f"{tag} {label}  ->  {detail}")
        lines.append(f"{tag} {label}  ->  {detail}")
        time.sleep(0.4)

    print("\n== B. WHO GHO 甲状腺癌/癌症死亡率指标检索 ==")
    lines.append("\n== B. WHO GHO 甲状腺癌/癌症死亡率指标检索 ==")
    try:
        total, hits = _who_indicator_hits()
        print(f"[OK] WHO GHO 指标总数: {total}; 匹配 'thyroid/cancer/mortal/neoplasm' 共 {len(hits)} 个:")
        lines.append(f"[OK] 指标总数 {total}; 匹配 {len(hits)} 个:")
        if hits:
            for code, name in hits:
                print(f"      - {code} | {name}")
                lines.append(f"    - {code} | {name}")
        else:
            print("      (无匹配)")
            lines.append("    (无匹配)")
    except Exception as e:
        print(f"[FAIL] WHO GHO 指标检索失败: {type(e).__name__}: {str(e)[:120]}")
        lines.append(f"[FAIL] WHO GHO 指标检索失败: {type(e).__name__}: {str(e)[:120]}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
    os.makedirs(out_dir, exist_ok=True)
    report = os.path.join(out_dir, "gco_who_probe.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n报告已写入: {report}")


if __name__ == "__main__":
    main()
