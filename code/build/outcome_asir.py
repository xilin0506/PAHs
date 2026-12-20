"""
outcome_asir.py — IHME GBD 2023 甲状腺癌 ASIR -> ISO3 长表

过滤: measure=发病率 & cause=甲状腺癌 & age=年龄标准化 & metric=率
输出: output/asir_country.csv   列: iso3, year, sex, asir  (sex in {female, male})
      output/unmatched_countries.csv  未匹配中文国名
"""
import os
import importlib.util

import pandas as pd

_CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
_spec = importlib.util.spec_from_file_location("cfg", _CFG_PATH)
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

# 中文国名 -> ISO3 (覆盖 IHME 204 个国家/地区)
CN2ISO3 = {
    "不丹": "BTN", "东帝汶民主共和国": "TLS", "中国": "CHN", "中非共和国": "CAF",
    "丹麦": "DNK", "乌克兰": "UKR", "乌兹别克斯坦": "UZB", "乌干达": "UGA",
    "乌拉圭": "URY", "乍得": "TCD", "也门": "YEM", "亚美尼亚": "ARM",
    "以色列": "ISR", "伊拉克": "IRQ", "伊朗伊斯兰共和国": "IRN", "伯利兹城": "BLZ",
    "佛得角": "CPV", "俄罗斯": "RUS", "保加利亚": "BGR", "克罗地亚": "HRV",
    "关岛": "GUM", "冈比亚": "GMB", "冰岛": "ISL", "几内亚": "GIN",
    "几内亚比绍": "GNB", "刚果": "COG", "刚果民主共和国": "COD", "利比亚": "LBY",
    "利比里亚": "LBR", "加拿大": "CAN", "加纳": "GHA", "加蓬": "GAB",
    "匈牙利": "HUN", "北马其顿": "MKD", "北马里亚纳群岛": "MNP", "南苏丹": "SSD",
    "南非": "ZAF", "博茨瓦纳": "BWA", "卡塔尔": "QAT", "卢旺达": "RWA",
    "卢森堡公国": "LUX", "印度": "IND", "印度尼西亚": "IDN", "危地马拉": "GTM",
    "厄瓜多尔": "ECU", "厄立特里亚国": "ERI", "古巴": "CUB", "台湾": "TWN",
    "吉尔吉斯斯坦": "KGZ", "吉布提": "DJI", "哈萨克斯坦": "KAZ", "哥伦比亚": "COL",
    "哥斯达黎加": "CRI", "喀麦隆": "CMR", "图瓦卢": "TUV", "土库曼斯坦": "TKM",
    "土耳其": "TUR", "圣卢西亚岛": "LCA", "圣基茨和尼维斯联邦": "KNA",
    "圣多美和普林西比民主共和国": "STP", "圣文森特和格林纳丁斯": "VCT",
    "圣马力诺共和国": "SMR", "圭亚那": "GUY", "坦桑尼亚联合共和国": "TZA",
    "埃及": "EGY", "埃塞俄比亚": "ETH", "基里巴斯": "KIR", "塔吉克斯坦": "TJK",
    "塞内加尔": "SEN", "塞尔维亚": "SRB", "塞拉利昂": "SLE", "塞浦路斯": "CYP",
    "塞舌尔": "SYC", "墨西哥": "MEX", "多哥": "TGO", "多米尼加共和国": "DOM",
    "多米尼加岛": "DMA", "大韩民国": "KOR", "奥地利": "AUT",
    "委内瑞拉玻利瓦尔共和国": "VEN", "孟加拉国": "BGD", "安哥拉": "AGO",
    "安提瓜和巴布达": "ATG", "安道尔共和国": "AND", "密克罗尼西亚联邦": "FSM",
    "尼加拉瓜": "NIC", "尼日利亚": "NGA", "尼日尔": "NER", "尼泊尔": "NPL",
    "巴勒斯坦": "PSE", "巴哈马": "BHS", "巴基斯坦": "PAK", "巴巴多斯": "BRB",
    "巴布亚新几内亚": "PNG", "巴拉圭": "PRY", "巴拿马": "PAN", "巴林岛": "BHR",
    "巴西": "BRA", "布基纳法索": "BFA", "布隆迪": "BDI", "希腊": "GRC",
    "帕劳共和国": "PLW", "库克群岛": "COK", "德国": "DEU", "意大利": "ITA",
    "所罗门群岛": "SLB", "托克劳群岛": "TKL", "拉脱维亚": "LVA", "挪威": "NOR",
    "捷克共和国": "CZE", "摩尔多瓦共和国": "MDA", "摩洛哥": "MAR",
    "摩纳哥公国": "MCO", "文莱达鲁萨兰国": "BRN", "斐济": "FJI", "斯威士兰": "SWZ",
    "斯洛伐克": "SVK", "斯洛文尼亚": "SVN", "斯里兰卡": "LKA", "新加坡": "SGP",
    "新西兰": "NZL", "日本": "JPN", "智利": "CHL", "朝鲜民主主义人民共和国": "PRK",
    "柬埔寨": "KHM", "格林纳达": "GRD", "格陵兰": "GRL", "格鲁吉亚": "GEO",
    "比利时": "BEL", "毛里塔尼亚": "MRT", "毛里求斯": "MUS", "汤加": "TON",
    "沙特阿拉伯": "SAU", "法国": "FRA", "波兰": "POL", "波多黎各": "PRI",
    "波斯尼亚和黑塞哥维那": "BIH", "泰国": "THA", "津巴布韦": "ZWE",
    "洪都拉斯": "HND", "海地": "HTI", "澳大利亚": "AUS", "爱尔兰": "IRL",
    "爱沙尼亚": "EST", "牙买加": "JAM", "特立尼达拉岛和多巴哥": "TTO",
    "玻利维亚国": "BOL", "瑙鲁共和国": "NRU", "瑞典": "SWE", "瑞士": "CHE",
    "瓦努阿图": "VUT", "白俄罗斯": "BLR", "百慕大": "BMU", "科威特": "KWT",
    "科摩罗": "COM", "科特廸亚": "CIV", "秘鲁": "PER", "突尼斯": "TUN",
    "立陶宛": "LTU", "索马里": "SOM", "约旦": "JOR", "纳米比亚": "NAM",
    "纽埃": "NIU", "缅甸": "MMR", "罗马尼亚": "ROU", "美利坚合众国": "USA",
    "美属维尔京群岛": "VIR", "美属萨摩亚群岛": "ASM", "老挝人民民主共和国": "LAO",
    "肯尼亚": "KEN", "芬兰": "FIN", "苏丹": "SDN", "苏里南": "SUR",
    "英国": "GBR", "荷兰": "NLD", "莫桑比克": "MOZ", "莱索托": "LSO",
    "菲律宾": "PHL", "萨尔瓦多": "SLV", "萨摩亚": "WSM", "葡萄牙": "PRT",
    "蒙古": "MNG", "西班牙": "ESP", "贝宁": "BEN", "赞比亚": "ZMB",
    "赤道几内亚": "GNQ", "越南": "VNM", "阿塞拜疆": "AZE", "阿富汗": "AFG",
    "阿尔及利亚": "DZA", "阿尔巴尼亚": "ALB", "阿拉伯叙利亚共和国": "SYR",
    "阿拉伯联合酋长国": "ARE", "阿曼": "OMN", "阿根廷": "ARG", "马尔他": "MLT",
    "马尔代夫": "MDV", "马拉维": "MWI", "马来西亚": "MYS", "马绍尔群岛": "MHL",
    "马达加斯加": "MDG", "马里": "MLI", "黎巴嫩": "LBN", "黑山共和国": "MNE",
}

SEX_MAP = {"男": "male", "女": "female"}


def main():
    cfg.ensure_dirs()
    df = pd.read_csv(cfg.IHME_CSV)

    # 过滤: 发病率 / 甲状腺癌 / 年龄标准化 / 率
    mask = (
        (df["measure_name"] == "发病率")
        & (df["cause_name"] == "甲状腺癌")
        & (df["age_name"] == "年龄标准化")
        & (df["metric_name"] == "率")
    )
    df = df[mask].copy()

    # 映射 ISO3
    df["iso3"] = df["location_name"].map(CN2ISO3)

    unmatched = sorted(df[df["iso3"].isna()]["location_name"].unique())
    if unmatched:
        pd.DataFrame({"location_name": unmatched}).to_csv(
            os.path.join(cfg.OUTCOME_DIR, "unmatched_countries.csv"), index=False
        )
    total_countries = df["location_name"].nunique()
    matched = df["iso3"].notna().sum() and df.dropna(subset=["iso3"])["location_name"].nunique()
    print(f"ISO3 匹配: {matched}/{total_countries} 国家 "
          f"({matched/total_countries*100:.1f}%); 未匹配 {len(unmatched)} 个")

    df = df.dropna(subset=["iso3"]).copy()
    df["sex"] = df["sex_name"].map(SEX_MAP)

    # 主分析期
    df = df[df["year"].between(min(cfg.ANALYSIS_YEARS), max(cfg.ANALYSIS_YEARS))]

    out = df[["iso3", "year", "sex", "val"]].rename(columns={"val": "asir"})
    out = out.sort_values(["iso3", "year", "sex"]).reset_index(drop=True)

    out_path = os.path.join(cfg.OUTCOME_DIR, "asir_country.csv")
    out.to_csv(out_path, index=False)
    print(f"Saved: {out_path}  ({len(out)} rows, {out['iso3'].nunique()} countries)")

    # 抽查
    chk = out[(out["iso3"] == "CHN") & (out["year"] == 2020)]
    for _, r in chk.iterrows():
        print(f"  CHN 2020 {r['sex']}: asir={r['asir']:.3f} /100k")


if __name__ == "__main__":
    main()
