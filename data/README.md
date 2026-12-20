# Data Introduction — 数据总览与说明

本项目研究**全球 PAHs 排放暴露与甲状腺癌年龄标化发病率（ASIR）的关联**（国家-年份-性别面板，2000–2021）。本目录集中管理项目全部数据，与代码（`scripts/`）、结果（`output/`）分离。

```text
data/
├── raw/                     # 原始数据（外部来源，不再改写）
│   ├── gems/                # GEMS v8.1 PAH 排放（主暴露来源）
│   │   ├── csv/             #   1,680 个部门级 CSV（40 化合物 × 42 年，1980–2021）
│   │   ├── tef/             #   TEF 权重表 xlsx（40 种化合物推荐 BaP 权重）
│   │   └── download_files.sh#   官方批量下载脚本（需登录 token）
│   ├── ihme/                # IHME GBD 2023 甲状腺癌结局
│   │   ├── incidence/       #   发病率 ASIR（主结局）
│   │   ├── deaths/{male,female}/   # 死亡率（敏感性 SEN-03）
│   │   └── daly/{male,female}/     # DALY 率（敏感性 SEN-03）
│   ├── worldbank/           # World Bank WDI 协变量（GDP/城镇化/PM2.5/超重/吸烟）
│   ├── globocan/            # GLOBOCAN 2024 甲状腺癌 ASR（外部交叉验证 SEN-11）
│   ├── naturalearth/        # Natural Earth 1:110m 国界 shapefile（地图绘制）
│   └── clbr_pahs/           # 全球国家/地区 Cl/Br-PAHs 排放资料 + 国家分类（扩展分析）
├── derived/                 # 脚本生成的中间数据（下游分析统一入口）
│   ├── exposure/            # 国家级年度 PAH 暴露（4 个 CSV）
│   ├── outcome/             # 国家级结局长表（ASIR/ASMR/DALY）
│   ├── covariates/          # 协变量（World Bank、WHO UHC）
│   ├── panel/               # 主分析面板（panel_covariates.csv 为一切下游分析的入口）
│   └── clbr/                # Cl/Br-PAH 扩展分析的中间数据
```

> 早期四化合物（EDGAR BaP/BbF/BkF/IcdP）口径数据未包含在本数据包中——最终论文采用 GEMS 40 种 PAH 口径，早期数据与主结果无关。对应旧脚本（`01/04/05/09/10/15–17`）仅供追溯，如需运行须另行下载 EDGAR 数据。

---

## 1. raw/ — 原始数据

### 1.1 GEMS PAH 排放（主暴露）

| 项目 | 说明 |
|---|---|
| 位置 | `raw/gems/csv/GEMS_<Compound>_<Year>.csv` |
| 来源 | GEMS v8.1（南方科技大学，https://gems.sustech.edu.cn ） |
| 内容 | 40 种 PAH 化合物 × 42 年（1980–2021）× 部门级排放，共 1,680 个 CSV |
| 单位 | Mg（吨）/ 年，按（国家 × 化合物 × 年份 × 部门）逐行 |
| 用途 | 经 `scripts/24_gems_exposure.py` 按国家-年份-化合物聚合，再用 TEF 加权为 BaP 当量 |
| 重新下载 | `scripts/23_gems_download.py`（需官网登录 token）或 `data/raw/gems/download_files.sh`（官方批量链接） |

### 1.2 TEF 权重表

| 项目 | 说明 |
|---|---|
| 位置 | `raw/gems/tef/GEMS_31种PAHs_BaP加权参数_甲状腺癌研究.xlsx` |
| 内容 | 40 种化合物的推荐 BaP 权重（TEF）、依据与证据等级（Nisbet & LaGoy 1992、Malcolm & Dobson 1994、OEHHA 等）；甲基化 PAH 按母体类似物赋值（0.001 / 0.01） |
| 用途 | `BaP_eq[c,t] = Σ_i E_i[c,t] × TEF_i`；`scripts/24`、`scripts/25` 读取 |

### 1.3 IHME GBD 2023（结局）

| 子目录 | 文件 | 内容 | 用途 |
|---|---|---|---|
| `incidence/` | `IHME-GBD_2023_DATA-c437ee83-1.csv` | 甲状腺癌发病率，年龄标准化率，分性别，204 国 | 主结局 `asir`（`scripts/02_outcome_asir.py`） |
| `deaths/male/`、`deaths/female/` | `…-371886f2-1.csv`、`…-333f68ba-1.csv` | 死亡率 ASMR | 敏感性 SEN-03 替代结局（`scripts/20_outcome_mortality.py`） |
| `daly/male/`、`daly/female/` | `…-1638738b-1.csv`、`…-c2a7d668-1.csv` | DALY 率 | 同上 |

- 来源：IHME GBD 2023 结果工具（https://vizhub.healthdata.org/gbd-results/ ）导出。
- 过滤条件（02 脚本）：`measure=发病率 & cause=甲状腺癌 & age=年龄标准化 & metric=率`，年份限定 2000–2021；中文国名经内置映射表转 ISO3。

### 1.4 World Bank WDI

| 项目 | 说明 |
|---|---|
| 位置 | `raw/worldbank/world_bank_data_2025-selected-columns.csv` |
| 指标 | 人均 GDP-PPP（NY.GDP.PCAP.PP.KD）、城镇化率（SP.URB.TOTL.IN.ZS）、PM2.5（EN.ATM.PM25.MC.M3）、超重率（SH.STA.OWAD.ZS）、吸烟率（SH.PRV.SMOK） |
| 用途 | 协变量；`scripts/06_download_worldbank.py` 也可直接从 API 重新拉取（生成 `derived/covariates/worldbank_covariates.csv`） |

### 1.5 WHO UHC

| 项目 | 说明 |
|---|---|
| 位置 | `derived/covariates/who_uhc.csv`（由 `scripts/08_download_who_uhc.py` 从 WHO GHO OData API 抓取） |
| 指标 | `UHC_INDEX_REPORTED`（0–100），稀疏年份（2000/2005/2010/2015/2017/2019/2021…） |
| 用途 | 仅作分层变量（按国家平均 UHC 中位数分层），不作连续协变量 |

### 1.6 GLOBOCAN 2024（外部交叉验证）

| 项目 | 说明 |
|---|---|
| 位置 | `raw/globocan/dataset-asr-inc-{males,females}-in-2024-thyroid.csv`；另含全癌种 xlsx（参考） |
| 内容 | 2024 年甲状腺癌年龄标化发病率（ASR，世界标准人口） |
| 用途 | SEN-11 外部一致性检验（`scripts/21_globocan_crossval.py`） |

### 1.7 Natural Earth 国界

| 项目 | 说明 |
|---|---|
| 位置 | `raw/naturalearth/ne_110m_admin_0_countries.{shp,dbf,shx,prj,cpg}` |
| 来源 | Natural Earth 1:110m Admin 0 – Countries（公有领域） |
| 用途 | 论文主图世界地图（`scripts/33`、`34`、`35`）；`pyshp`/cartopy 读取 |

### 1.8 Cl/Br-PAHs 排放资料（扩展分析）

| 项目 | 说明 |
|---|---|
| 位置 | `raw/clbr_pahs/全球各个国家地区CIBrPAHs排放量/`（Figure 3/4 xlsx）、`raw/clbr_pahs/国家分类2021/` |
| 用途 | Cl/Br-PAH 横截面与滞后扩展分析（`scripts/30`–`32`、`34`），产出见 `derived/clbr/` |

---

## 2. derived/ — 派生数据

### 2.1 exposure/（暴露）

| 文件 | 行数 | 生成脚本 | 说明 |
|---|---|---|---|
| `country_exposure_gems.csv` | 9,324（222 国 × 42 年） | `24_gems_exposure.py` | **主暴露**：40 种 PAH 按 TEF 加权 BaP-eq 总排放（Mg），列 `bap_eq_gems` |
| `country_exposure_gems_compound.csv` | 372,960（222 × 42 × 40） | `24_gems_exposure.py` | 逐化合物排放（Table G2 核对用），列 `compound`、`emission` |
| `country_exposure_methyl.csv` | 9,324 | `25_gems_exposure_split.py` | 甲基 PAH（10 种）TEF 加权，列 `bap_eq_methyl`（平行口径） |
| `country_exposure_all40.csv` | 9,324 | `25_gems_exposure_split.py` | 40 种合计加权，列 `bap_eq_all40`（平行口径） |

### 2.2 outcome/（结局）

| 文件 | 行数 | 生成脚本 | 说明 |
|---|---|---|---|
| `asir_country.csv` | 8,976（204 国 × 22 年 × 2 性别） | `02_outcome_asir.py` | 甲状腺癌 ASIR（/10 万），`sex ∈ {female, male}` |
| `asmr_country.csv` | 8,976 | `20_outcome_mortality.py` | ASMR（SEN-03） |
| `daly_rate_country.csv` | 8,976 | `20_outcome_mortality.py` | DALY 率（SEN-03） |

### 2.3 covariates/（协变量）

| 文件 | 生成脚本 | 说明 |
|---|---|---|
| `worldbank_covariates.csv` | `06_download_worldbank.py` | 国家-年份长表，含 `log_gdp` 等派生列 |
| `who_uhc.csv` | `08_download_who_uhc.py` | 国家-年份 UHC 指数 |

### 2.4 panel/（主分析面板 — 下游一切分析的入口）

| 文件 | 行数 | 列数 | 说明 |
|---|---|---|---|
| `panel_covariates.csv` | **8,624**（196 国 × 22 年 × 2 性别） | 19 | 含暴露（`log2_pah` 等 4 套口径）、结局（`log_asir`）、协变量（`log_gdp`、`urban_pct`、`pm25_lag10_15`、`overweight_rate`、`uhc_index`、`smoking_rate`） |
| `panel_main.csv` | 8,624 | 10 | 纯分析列（核心 + `log2_bap_only`） |
| `coverage_matrix.csv` | 5,060（230 国 × 22 年） | 5 | `has_pah/has_asir/has_covariates` 覆盖标记 |
| `panel_final.parquet` | 8,624 | — | 交付快照（`14_manifest.py`） |

关键派生列（`03_build_panel.py`）：`pah_lag10_15` = t-15…t-10 年均值；`log2_pah = log2(pah+1e-6)`；`log_asir = log(asir+1e-6)`。

### 2.5 clbr/（扩展分析中间数据）

`clbr_emissions_country.csv`、`clbr_cross_section.csv`、`total_clbr_*` 等 12 个文件，由 `scripts/30`–`32`、`34` 生成，用于 Cl/Br-PAH 扩展分析（不属于论文主结果）。

---

## 3. 数据链总览

```text
raw/gems/csv ──24──> derived/exposure/country_exposure_gems.csv ─┐
raw/gems/tef（TEF 权重）                                          │
raw/ihme/incidence ──02──> derived/outcome/asir_country.csv ──────┼──03──> derived/panel/panel_covariates.csv
raw/ihme/deaths,daly ──20──> asmr/daly_rate_country.csv           │              │
raw/worldbank ──06──> derived/covariates/worldbank_covariates.csv ┤              ├─> 07 FE 回归 / 11 ML / 12 XAI
derived/covariates/who_uhc.csv ───────────────────────────────────┘              ├─> 13/22 敏感性 / 21 GLOBOCAN
                                                                                  ├─> 33→35 论文主图
raw/globocan ──21（交叉验证）        raw/naturalearth ──33/34/35（地图）          └─> 36–39 补充材料
```

## 4. 校验基准（复现核对用）

| 数据 | 校验点 |
|---|---|
| `country_exposure_gems_compound.csv` | 372,960 行；40 化合物；222 国 |
| `country_exposure_gems.csv` | 9,324 行 |
| `asir_country.csv` | 8,976 行；204 国；22 年；2 性别 |
| `panel_covariates.csv` | 8,624 行；196 国 |
| `coverage_matrix.csv` | 5,060 行 |
| 调整模型（lag10–15） | female β=0.1135（+12.0%/倍增，p<0.001）；male β=0.0808（+8.4%，p=0.002） |

执行顺序、参数口径与完整复现步骤见 [`docs/09_可复现工作流.md`](../docs/09_可复现工作流.md)。
