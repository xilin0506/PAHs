"""
18_gbd_deaths_daly_test.py — 实测 GBD Deaths/DALY 数据下载通道是否通畅

目标 (SEN-03 替代结局):
  从 IHME GBD 2023 下载甲状腺癌的 Deaths(死亡率) 与 DALYs, 以落地
  替代结局敏感性 (发病率 ASIR vs 死亡率 ASMR / DALY rate)。

关键事实 (已从本地已有 GBD CSV 确认):
  - 本地已有: IHME-GBD_2023_DATA-c437ee83-1.csv, 仅含 measure_name=发病率(measure_id=6)
  - cause_id=480 甲状腺癌; age_id=27 年龄标准化; metric_id: 率=3 / 百分比=2 / 数=1
  - GBD measure_id: 1=Deaths(死亡), 2=DALYs, 3=YLDs, 4=YLLs, 5=Prevalence, 6=Incidence

已知限制 (据 IHME 官方文档):
  - GBD Results Tool 下载 CSV 需要注册账号并登录 (vizhub.healthdata.org/gbd-results/)
  - 官方 API 需要 Authorization: Bearer <IHME_API_TOKEN> (api.healthdata.org)

本脚本只做"通道探测", 不做真实数据下载; 输出三类结论:
  [OK]      目标主机可达 (网络通)
  [AUTH]    网络通但需要认证 token/账号 (匿名被拒)
  [BLOCKED] 网络不可达 (SSL/防火墙/超时/EOF)
"""
import os
import sys
import time

import requests

# 探测目标: (标签, URL, 期望)
TARGETS = [
    ("基线(清华PyPI, 已知可达)", "https://pypi.tuna.tsinghua.edu.cn/simple/", "baseline"),
    ("GBD Results Tool UI", "https://vizhub.healthdata.org/gbd-results/", "ui"),
    ("GBD 官方 API (Deaths 示例)", (
        "https://api.healthdata.org/gbd/v1/estimates"
        "?measure_id=1&cause_id=480&location_id=6&age_id=27&metric_id=3&sex_id=1&year_id=2020"
    ), "api"),
    ("GBD 官方 API (DALYs 示例)", (
        "https://api.healthdata.org/gbd/v1/estimates"
        "?measure_id=2&cause_id=480&location_id=6&age_id=27&metric_id=3&sex_id=1&year_id=2020"
    ), "api"),
    ("GHDx 目录", "https://ghdx.healthdata.org/", "catalog"),
]

_UA = {"User-Agent": "pah-thyroid/1.0 (research; GBD deaths/daly downloader test)"}
TIMEOUT = 20


def _probe(url):
    """返回 (status_text, detail)。status_text 见文件头三类结论。"""
    try:
        r = requests.get(url, headers=_UA, timeout=TIMEOUT, stream=True)
        code = r.status_code
        # 只读一点点以触发真实连接/握手, 然后关闭
        try:
            next(r.iter_content(1), None)
        except Exception:
            pass
        r.close()
        if code in (401, 403):
            return "AUTH", f"HTTP {code} (需认证 token/账号, 网络本身通)"
        if code < 400:
            return "OK", f"HTTP {code} (可达)"
        return "AUTH", f"HTTP {code} (被拒/需认证)"
    except requests.exceptions.SSLError as e:
        return "BLOCKED", f"SSL 错误: {type(e).__name__}"
    except requests.exceptions.ConnectTimeout as e:
        return "BLOCKED", f"连接超时: {type(e).__name__}"
    except requests.exceptions.ReadTimeout as e:
        return "BLOCKED", f"读取超时: {type(e).__name__}"
    except requests.exceptions.ConnectionError as e:
        return "BLOCKED", f"连接错误: {type(e).__name__} ({str(e)[:120]})"
    except Exception as e:
        return "BLOCKED", f"{type(e).__name__}: {str(e)[:160]}"


def main():
    lines = ["GBD Deaths/DALY 下载通道探测",
             f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    ok = auth = blocked = 0
    for label, url, kind in TARGETS:
        status, detail = _probe(url)
        if status == "OK":
            ok += 1
        elif status == "AUTH":
            auth += 1
        else:
            blocked += 1
        tag = {"OK": "[OK]      ", "AUTH": "[AUTH]    ", "BLOCKED": "[BLOCKED] "}[status]
        lines.append(f"{tag} {label}\n         {detail}\n         {url}")
        print(f"{tag} {label}  ->  {detail}")
        time.sleep(0.5)

    # 结论
    lines.append("")
    if blocked == 0 and auth >= 1:
        verdict = ("结论: 网络通道可达, 但 GBD 官方 API 需要 IHME 账号/token "
                   "(Bearer Authorization) 才能下载 Deaths/DALYs 数据。")
    elif blocked > 0 and ok == 0:
        verdict = "结论: GBD 相关主机在沙箱内不可达 (SSL/防火墙阻断)。"
    elif blocked > 0 and ok >= 1:
        verdict = ("结论: 部分可达、部分受阻 (基线可达则说明脚本网络栈正常, "
                   "受阻的是目标主机)。")
    else:
        verdict = "结论: 全部可达 (可继续落地下载脚本)。"
    lines.append(verdict)
    print("\n" + verdict)

    # 若 api 需要 token, 给出可操作的下一步
    lines.append("")
    lines.append("后续若落地真实下载, 二选一:")
    lines.append("  1) 提供 IHME_API_TOKEN 环境变量 -> 用 api.healthdata.org/gbd/v1/estimates 拉取;")
    lines.append("  2) 在 vizhub.healthdata.org/gbd-results/ 手动导出 measure=Deaths/DALYs 的 CSV,")
    lines.append("     放入 input 后由 02 类似脚本处理 (无需 token, 但需人工下载)。")

    # 落盘探测报告 (复用人口网格 SOURCE 同级目录风格, 放 output/ 下便于留痕)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
    os.makedirs(out_dir, exist_ok=True)
    report = os.path.join(out_dir, "gbd_download_probe.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n报告已写入: {report}")


if __name__ == "__main__":
    main()
