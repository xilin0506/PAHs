# Reproduction Guide: From Raw Data to Paper Outputs

This document describes the **complete execution chain**. Anyone with this repository can
reproduce all numerical results, main figures and supplementary materials by following the
steps below in order.

- All paths are relative to the repository root.
- Run scripts as `python code/<script>.py` with the repository root as working directory.
- The random seed is fixed at `20260731` (`code/config.py`); no manual setup needed.

---

## 0. Two reproduction modes

| Mode | Starting point | Steps | Use case |
|---|---|---|---|
| A. Full pipeline | `data/raw/gems/csv/` (1,680 sector-level GEMS CSVs) | Steps 1–10 | Re-aggregate exposure from source tables |
| B. Fast track (recommended) | Already-aggregated `data/derived/exposure/*.csv`, `data/derived/outcome/asir_country.csv`, covariate CSVs | Steps 4–10 | Reproduce statistics, ML and figures |

> Mode B: to fully reproduce the sensitivity forest plot (SEN-03), also run Step 2
> (`build/outcome_mortality.py`) first; the two corresponding entries are skipped if the
> files are absent.

## 1. Software environment

Python 3.12 with pinned packages (`requirements.txt`): numpy 2.2.6, pandas 2.3.3,
scikit-learn 1.9.0, xgboost 3.4.0, lightgbm 4.7.0, shap 0.52.0, statsmodels 0.14.6,
linearmodels 7.0, xarray 2026.7.0, netCDF4, pyshp, pyarrow, matplotlib, python-docx,
openpyxl.

```bash
python -m pip install -r requirements.txt
```

## 2. Directory conventions

```
<repo root>/
├── code/                     # All analysis scripts, run in numeric order
├── data/raw/                 # Public source data (not modified by scripts)
├── data/derived/             # Script-generated intermediates
│   ├── exposure/  outcome/  covariates/  panel/  clbr/
├── supplement/               # Final supplementary materials (files, as published)
└── output/                   # Created at runtime: tables/, figures/, paper_figures/, cache/
```

## 3. Step 1 — Exposure construction

```bash
python code/download/gems.py      # optional: re-download the 1,680 GEMS CSVs (token required)
python code/build/exposure.py      # aggregate + TEF-weight
python code/build/exposure_split.py
```

| Script | Input | Output | Checkpoint |
|---|---|---|---|
| `build/exposure.py` | `data/raw/gems/csv/*`, TEF xlsx | `data/derived/exposure/country_exposure_gems.csv` (9,324 rows = 222 countries × 42 years); `…_compound.csv` (372,960 rows = 222 × 42 × 40) | 40 unique compounds; each 9,324 rows with `sum(emission) > 0` |
| `build/exposure_split.py` | compound-level table | `country_exposure_methyl.csv`, `country_exposure_all40.csv` | 9,324 rows each, 222 countries |

> Exposure definition: `BaP_eq[c,t] = Σ_i E_i[c,t] × TEF_i`, total emissions in Mg.
> TEFs are the "recommended BaP weights" from the weight table; methylated PAHs inherit
> the parent-analogue TEF (0.001 / 0.01).

## 4. Step 2 — Outcomes

```bash
python code/build/outcome_asir.py
python code/build/outcome_mortality.py   # SEN-03 only
```

| Output | Checkpoint |
|---|---|
| `data/derived/outcome/asir_country.csv` | 8,976 rows = 204 countries × 22 years (2000–2021) × 2 sexes; `sex ∈ {female, male}` |
| `unmatched_countries.csv` | Unmatched country names; normally empty |
| `asmr_country.csv`, `daly_rate_country.csv` | 204 × 22 × 2 rows each |

## 5. Step 3 — Covariates

```bash
python code/download/worldbank.py  # → data/derived/covariates/worldbank_covariates.csv
python code/download/uhc.py    # → data/derived/covariates/who_uhc.csv
```

Skip if the CSVs are already present (both files ship with the repository).

## 6. Step 4 — Main panel

```bash
python code/build/panel.py
```

| Output | Checkpoint |
|---|---|
| `panel_covariates.csv` | **8,624 rows = 196 countries × 22 years × 2 sexes**, 19 columns |
| `panel_main.csv` | 8,624 rows, 10 columns (analysis columns only) |
| `coverage_matrix.csv` | 5,060 rows = 230 countries × 22 years (`has_pah/has_asir/has_covariates`) |

Key derived columns: `pah_lag10_15` (mean over t−15…t−10), `log2_pah = log2(pah+1e-6)`;
analogous `bap_only_*`, `methyl_*`, `all40_*`; covariates `log_gdp`, `urban_pct`,
`pm25_lag10_15`, `overweight_rate`, `uhc_index`.

## 7. Step 5 — Main analysis: fixed effects + RCS

```bash
python code/analysis/fe_regression.py
```

Outputs: `table_s8_fe_main_results.csv` (unadjusted FE), `table_s9_fe_adjusted_results.csv`
(crude / adjusted / adjusted_obesity, by sex), `table_s10_rcs_nonlinearity.csv`,
`table_rcs_dose_response.csv`, `table_uhc_stratified.csv`, `table_s11_robust_main.csv`
(robust main result excluding countries with unreliable exposure), and the excluded-country list.

**Checkpoint (adjusted model, lag 10–15):** female β = 0.1135 (+12.0% per doubling,
p < 0.001); male β = 0.0808 (+8.4% per doubling, p = 0.002). Robust main analysis:
male β = 0.0806 (p = 0.002).

## 8. Step 6 — Machine learning

```bash
python code/analysis/ml_models.py
```

| Output | Checkpoint |
|---|---|
| `output/tables/table_ml_performance.csv` | 5 models × 3 validation schemes (country-grouped CV / temporal hold-out / leave-one-continent-out) |
| `output/cache/ml_best_model.pkl` | Reused by the XAI step |
| `ml_best_model.txt` | Currently `MLP` (lowest temporal-holdout RMSE) |

Constraints: 8-feature whitelist; `iso3 / country_name / cases / asir` never enter the
feature set; scalers fit within training folds only; outer 5-fold GroupKFold, inner
3-fold tuning; temporal split train ≤ 2016 / test ≥ 2017.

## 9. Step 7 — Explainable AI

```bash
python code/analysis/xai.py
```

Outputs: `shap_values.csv` (global mean |SHAP|), `shap_values_detail.csv`,
`ale_curve.csv` (1-D ALE, 20 quantile bins), `interaction_pah_uhc.csv`,
`interaction_pah_pm25.csv`.

## 10. Step 8 — Sensitivity analyses

```bash
python code/analysis/sensitivity.py
python code/analysis/robustness.py
python code/analysis/globocan_crossval.py       # external GLOBOCAN 2024 cross-validation (SEN-11)
python code/analysis/methyl_regression.py       # methylated-PAH parallel exposure
python code/analysis/all40_regression.py        # 40-compound total parallel exposure
python code/analysis/joint_regression.py        # mutual adjustment + collinearity diagnostics
```

Outputs: `forest_plot_data.csv` (SEN-01…SEN-13), `lag_response_scan.csv`,
`table_full_covariate_model.csv`, `table_region_heterogeneity.csv`,
`table_effect_size_context.csv`, `globocan_cross_validation.csv`,
`table_methyl_results.csv`, `table_all40_results.csv`, `table_joint_results.csv`.

## 11. Step 9 — Main figures

```bash
python code/figures/exploratory.py           # exploratory trend / dose–response figures
python code/figures/main.py # per-panel figures + output/paper_figures/source_data/*.csv
python code/figures/compose_main.py  # final A4 portrait main figure (panels A–G)
```

`figures/compose_main.py` reads only `output/paper_figures/source_data/`, so **`figures/main.py` must run first**. Final
outputs: `Main_Figure_A4_Arial.{png,pdf,svg,tiff}`, `Main_Figure_A4_TimesNewRoman.*`,
and per-panel split files.

## 12. Step 10 — Supplementary materials

The assembled supplementary package (7 tables, 7 figures, 4 text sections,
`Supplementary_Materials.docx`, `Supplementary_Tables.xlsx`) is provided as final files
under `supplement/`. All numbers in it derive from the tables regenerated in Steps 5–8.

## 13. Key parameters and definitions

| Item | Setting |
|---|---|
| Analysis period | 2000–2021 (outcome years); exposure traced back to 1980 |
| Exposure | GEMS 40 PAHs, TEF-weighted BaP-eq, total emissions in Mg |
| Lag window | Main: lag 10–15 (mean of t−15…t−10); sensitivity: 0–5, 5–10, 15–20 |
| Exposure transform | `log2(x + 1e-6)` |
| Outcome | GBD 2023 thyroid-cancer ASIR, `log(ASIR)` |
| Main model | Two-way fixed effects (country + year), country-clustered robust SE |
| Covariates | `log_gdp`, `urban_pct`, `pm25_lag10_15`; extended: `overweight_rate` |
| UHC | Stratification variable only (avoid over-adjustment) |
| RCS | 4 knots at quantiles (0.05, 0.35, 0.65, 0.95); median reference |
| ML target | `log_asir`; 8 features; blacklist `iso3/country_name/cases/asir` |
| Validation | Outer 5-fold GroupKFold (by country), inner 3-fold; temporal train ≤2016 / test ≥2017; leave-one-continent-out |
| XAI | TreeExplainer for tree models; KernelExplainer for MLP (background ≤100, explained ≤400) |
| Random seed | 20260731 |

## 14. Verification checklist

After running, check:

1. `country_exposure_gems_compound.csv` — 372,960 rows, 40 compounds, 222 countries.
2. `country_exposure_gems.csv` — 9,324 rows.
3. `asir_country.csv` — 8,976 rows, 204 countries, 22 years, 2 sexes.
4. `panel_covariates.csv` — 8,624 rows, 196 countries.
5. `table_s9_fe_adjusted_results.csv` — female adjusted β = 0.1135 (p < 0.001); male adjusted β = 0.0808 (p = 0.002).
6. `table_s11_robust_main.csv` — male primary β = 0.0806 (p = 0.002).
7. `ml_best_model.txt` = `MLP`; MLP temporal R² ≈ 0.811, RMSE ≈ 0.380.
8. Main figure `Main_Figure_A4_Arial.png` has 7 panels (A–G).

If a checkpoint fails, first check: exposure CSVs not overwritten by an older version;
`config.py` `LAG = (10, 15)`; sex labels lower-cased.

## 15. FAQ

| Symptom | Cause and fix |
|---|---|
| `download/gems.py` returns 401/403 | GEMS download token expired; obtain a fresh `accesstoken`, `x-device-id` and `Cookie` from the browser network panel after logging in (the shared script ships without credentials) |
| Map panels missing country borders | `data/raw/naturalearth/ne_110m_admin_0_countries.shp` missing; `figures/main.py` / `figures/compose_main.py` depend on it |
| PDF fonts substituted | Ensure `pdf.fonttype=42` and Arial available |
| ML ranking differs from the paper | Under country-grouped CV XGBoost/LightGBM beat MLP; under the temporal hold-out MLP wins — expected, see Supplementary Table ML2 notes |
