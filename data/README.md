# Data Introduction

This project studies the association between **global PAH emissions exposure** and
**thyroid cancer age-standardised incidence rates (ASIR)** in a country-year-sex panel
(2000–2021). This directory holds all project data, separated from code (`code/`) and
runtime results (`output/`).

```text
data/
├── raw/                     # Source data (public, read-only)
│   ├── gems/                # GEMS v8.1 PAH emissions (main exposure source)
│   │   ├── csv/             #   1,680 sector-level CSVs (40 compounds × 42 years, 1980–2021) — not in git, re-downloadable
│   │   ├── tef/             #   TEF weight table (recommended BaP weights for 40 compounds)
│   │   └── download_files.sh#   official batch-download script (login token required)
│   ├── ihme/                # IHME GBD 2023 thyroid-cancer outcomes
│   │   ├── incidence/       #   ASIR (primary outcome)
│   │   ├── deaths/{male,female}/   # ASMR (sensitivity SEN-03)
│   │   └── daly/{male,female}/     # DALY rates (sensitivity SEN-03)
│   ├── worldbank/           # World Bank WDI covariates (GDP, urbanisation, PM2.5, overweight, smoking)
│   ├── globocan/            # GLOBOCAN 2024 thyroid ASR (external cross-validation, SEN-11)
│   ├── naturalearth/        # Natural Earth 1:110m country boundaries (mapping)
│   └── clbr_pahs/           # Global Cl/Br-PAH emissions data + country classification (extension analysis)
└── derived/                 # Script-generated intermediates (entry point for downstream analyses)
    ├── exposure/            # Country-year PAH exposure (4 CSVs)
    ├── outcome/             # Country-year-sex outcome long tables (ASIR/ASMR/DALY)
    ├── covariates/          # Covariates (World Bank, WHO UHC)
    ├── panel/               # Main analysis panel (panel_covariates.csv = input to all downstream analyses)
    └── clbr/                # Cl/Br-PAH extension-analysis intermediates
```

---

## 1. raw/ — source data

### 1.1 GEMS PAH emissions (main exposure)

| Item | Description |
|---|---|
| Location | `raw/gems/csv/GEMS_<Compound>_<Year>.csv` (not in git — re-download via `code/download/gems.py` or `download_files.sh`) |
| Source | GEMS v8.1 (SUSTech, https://gems.sustech.edu.cn ) |
| Content | 40 PAH compounds × 42 years (1980–2021) × sector-level emissions; 1,680 CSVs |
| Units | Mg (tonnes) per year, rows of country × compound × year × sector |
| Use | Aggregated to country-year-compound by `code/build/exposure.py`, then TEF-weighted to BaP equivalents |

### 1.2 TEF weight table

| Item | Description |
|---|---|
| Location | `raw/gems/tef/GEMS_TEF_weights_BaPeq_40compounds.xlsx` |
| Content | Recommended BaP weights (TEFs), rationale and evidence grade for 40 compounds (Nisbet & LaGoy 1992, Malcolm & Dobson 1994, OEHHA, etc.); methylated PAHs inherit parent-analogue weights (0.001 / 0.01) |
| Use | `BaP_eq[c,t] = Σ_i E_i[c,t] × TEF_i`; read by `code/24`, `code/25` |

### 1.3 IHME GBD 2023 (outcomes)

| Subdirectory | File | Content | Use |
|---|---|---|---|
| `incidence/` | `IHME-GBD_2023_DATA-c437ee83-1.csv` | Thyroid-cancer incidence, age-standardised rate, by sex, 204 countries | Primary outcome `asir` (`code/build/outcome_asir.py`) |
| `deaths/{male,female}/` | `…-371886f2-1.csv`, `…-333f68ba-1.csv` | Mortality (ASMR) | Alternative outcome SEN-03 (`code/build/outcome_mortality.py`) |
| `daly/{male,female}/` | `…-1638738b-1.csv`, `…-c2a7d668-1.csv` | DALY rates | Same |

Source: IHME GBD 2023 results tool (https://vizhub.healthdata.org/gbd-results/ ). Filters
applied by `build/outcome_asir.py`: measure = incidence, cause = thyroid cancer, age = age-standardised,
metric = rate; years 2000–2021; country names mapped to ISO3.

### 1.4 World Bank WDI

| Item | Description |
|---|---|
| Location | `raw/worldbank/world_bank_data_2025-selected-columns.csv` |
| Indicators | GDP per capita PPP (NY.GDP.PCAP.PP.KD), urban share (SP.URB.TOTL.IN.ZS), PM2.5 (EN.ATM.PM25.MC.M3), overweight (SH.STA.OWAD.ZS), smoking (SH.PRV.SMOK) |
| Use | Covariates; `code/download/worldbank.py` can also re-fetch from the API |

### 1.5 WHO UHC

| Item | Description |
|---|---|
| Location | `derived/covariates/who_uhc.csv` (fetched by `code/download/uhc.py` from WHO GHO OData) |
| Indicator | `UHC_INDEX_REPORTED` (0–100), sparse measurement years |
| Use | Stratification variable only (median country-average UHC split); not a continuous covariate |

### 1.6 GLOBOCAN 2024 (external cross-validation)

| Item | Description |
|---|---|
| Location | `raw/globocan/dataset-asr-inc-{males,females}-in-2024-thyroid.csv` |
| Content | 2024 thyroid-cancer age-standardised rates (world standard population) |
| Use | SEN-11 external consistency check (`code/analysis/globocan_crossval.py`) |

### 1.7 Natural Earth boundaries

| Item | Description |
|---|---|
| Location | `raw/naturalearth/ne_110m_admin_0_countries.{shp,dbf,shx,prj,cpg}` |
| Source | Natural Earth 1:110m Admin 0 – Countries (public domain) |
| Use | World maps in the main figure (`code/33`, `code/35`) |

### 1.8 Cl/Br-PAH emissions data (extension analysis)

| Item | Description |
|---|---|
| Location | `raw/clbr_pahs/全球各个国家地区CIBrPAHs排放量/` (Figure 3/4 workbooks), `raw/clbr_pahs/国家分类2021/` |
| Use | Cl/Br-PAH cross-sectional and lagged extension analyses (`code/30`–`32`, `34`); outputs in `derived/clbr/` |

---

## 2. derived/ — generated data

### 2.1 exposure/

| File | Rows | Script | Description |
|---|---|---|---|
| `country_exposure_gems.csv` | 9,324 (222 countries × 42 years) | `build/exposure.py` | **Main exposure**: 40-PAH TEF-weighted BaP-eq total emissions (Mg), column `bap_eq_gems` |
| `country_exposure_gems_compound.csv` | 372,960 (222 × 42 × 40) | `build/exposure.py` | Compound-level emissions (Table G2 verification) |
| `country_exposure_methyl.csv` | 9,324 | `build/exposure_split.py` | Methylated PAHs (10 compounds) TEF-weighted, column `bap_eq_methyl` |
| `country_exposure_all40.csv` | 9,324 | `build/exposure_split.py` | 40-compound total, column `bap_eq_all40` |

### 2.2 outcome/

| File | Rows | Script | Description |
|---|---|---|---|
| `asir_country.csv` | 8,976 (204 × 22 × 2 sexes) | `build/outcome_asir.py` | Thyroid-cancer ASIR (per 100,000), `sex ∈ {female, male}` |
| `asmr_country.csv` | 8,976 | `build/outcome_mortality.py` | ASMR (SEN-03) |
| `daly_rate_country.csv` | 8,976 | `build/outcome_mortality.py` | DALY rate (SEN-03) |

### 2.3 covariates/

| File | Script | Description |
|---|---|---|
| `worldbank_covariates.csv` | `download/worldbank.py` | Country-year long table incl. `log_gdp` |
| `who_uhc.csv` | `download/uhc.py` | Country-year UHC index |

### 2.4 panel/ — main analysis panel (entry point for all downstream analyses)

| File | Rows | Columns | Description |
|---|---|---|---|
| `panel_covariates.csv` | **8,624** (196 × 22 × 2) | 19 | Exposure (4 definitions), outcome (`log_asir`), covariates (`log_gdp`, `urban_pct`, `pm25_lag10_15`, `overweight_rate`, `uhc_index`, `smoking_rate`) |
| `panel_main.csv` | 8,624 | 10 | Analysis columns only |
| `coverage_matrix.csv` | 5,060 (230 × 22) | 5 | `has_pah/has_asir/has_covariates` coverage flags |
| `panel_final.parquet` | 8,624 | — | Delivery snapshot (`14_manifest.py`) |

Key derived columns (`build/panel.py`): `pah_lag10_15` = mean over t−15…t−10;
`log2_pah = log2(pah+1e-6)`; `log_asir = log(asir+1e-6)`.

### 2.5 clbr/

12 files (`clbr_emissions_country.csv`, `clbr_cross_section.csv`, `total_clbr_*`, …)
generated by `code/30`–`32` and `34` for the Cl/Br-PAH extension analysis (not part of
the paper's main results).

---

## 3. Data lineage

```text
raw/gems/csv ──24──> derived/exposure/country_exposure_gems.csv ─┐
raw/gems/tef (TEF weights)                                       │
raw/ihme/incidence ──02──> derived/outcome/asir_country.csv ─────┼──03──> derived/panel/panel_covariates.csv
raw/ihme/deaths,daly ──20──> asmr/daly_rate_country.csv          │              │
raw/worldbank ──06──> derived/covariates/worldbank_covariates.csv┤              ├─> 07 FE regression / 11 ML / 12 XAI
derived/covariates/who_uhc.csv ──────────────────────────────────┘              ├─> 13/22 sensitivity / 21 GLOBOCAN
                                                                                ├─> 33→35 main figures
raw/globocan ──21 (cross-validation)   raw/naturalearth ──33/35 (maps)          └─> supplement/ (final files)
```

## 4. Validation benchmarks

| Dataset | Checkpoint |
|---|---|
| `country_exposure_gems_compound.csv` | 372,960 rows; 40 compounds; 222 countries |
| `country_exposure_gems.csv` | 9,324 rows |
| `asir_country.csv` | 8,976 rows; 204 countries; 22 years; 2 sexes |
| `panel_covariates.csv` | 8,624 rows; 196 countries |
| `coverage_matrix.csv` | 5,060 rows |
| Adjusted model (lag 10–15) | female β = 0.1135 (+12.0% per doubling, p < 0.001); male β = 0.0808 (+8.4%, p = 0.002) |

Execution order, parameter definitions and the full reproduction chain:
[docs/REPRODUCTION.md](../docs/REPRODUCTION.md).
