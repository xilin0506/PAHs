# Machine Learning Research Data Reporting Checklist — Responses

> Wiley "Machine Learning Research Data Reporting Checklist" (November 2022) filled out for the manuscript
> *"Global PAH emissions exposure and thyroid cancer incidence: an ecological panel study with machine learning and explainable AI"*.
> All statements refer to the code/data package at https://github.com/xilin0506/PAHs .

---

## 1. Type of Machine Learning Algorithm

**☑ Supervised Learning**

- **What type?** Regression on a country-year-sex panel (outcome: log-transformed thyroid-cancer ASIR). Five model families were trained head-to-head:
  1. **ElasticNet** — regularised linear regression (baseline, interpretable);
  2. **Random Forest** — bagged decision trees (non-linear, explainable via TreeSHAP);
  3. **XGBoost** — gradient-boosted trees;
  4. **LightGBM** — gradient-boosted trees;
  5. **Multi-layer perceptron (MLP)** — shallow deep-learning regressor (best temporal-extrapolation performance).
- Explainability layer: TreeExplainer (SHAP) for the tree ensembles, KernelExplainer for the MLP, plus 1-D ALE curves and 2-D interaction analyses.

## 2. Programming Language

**☑ Python** (3.12; pinned environment in `requirements.txt`: numpy 2.2.6, pandas 2.3.3, scikit-learn 1.9.0, xgboost 3.4.0, lightgbm 4.7.0, shap 0.52.0, statsmodels 0.14.6, linearmodels 7.0).

## 3. Rationale and Ethics

**Input variables (8, whitelist-locked in `code/config.py`):** log₂-transformed lagged PAH BaP-equivalent emissions (`log2_pah`, lag 10–15 years, country-level total Mg); per-capita GDP-PPP (`log_gdp`); urbanisation share (`urban_pct`); lagged ambient PM2.5 (`pm25_lag10_15`); UHC service-coverage index (`uhc_index`); overweight prevalence (`overweight_rate`); calendar `year`; sex indicator (`sex_female`). Identifiers and the outcome (`iso3`, `country_name`, `cases`, `asir`) are hard-blacklisted from the feature set.

**Output variable:** log thyroid-cancer ASIR (`log_asir`) per country-year-sex.

**Advantages over simpler computational methods:** (i) the two-way fixed-effects panel regression provides a causal-orientation association estimate with country and year effects and clustered SEs, but assumes linearity; the ML ensemble tests and captures non-linear dose–response (RCS/ALE confirmed non-linearity) and covariate interactions that simpler methods miss; (ii) three validation schemes (country-grouped CV, temporal hold-out, leave-one-continent-out) quantify geographic and temporal transferability, which simple in-sample fits cannot; (iii) SHAP/ALE decomposition identifies which covariates drive predictions, closing the interpretability gap usually claimed for black-box models. Training is lightweight (CPU, minutes; no GPU/energy-intensive training).

**Ethics:** Secondary analysis of fully aggregated, de-identified public data at country-year level (no individual-level or animal data). No human subjects were involved, therefore IRB/ethics-committee approval and informed consent were not required. Data use complies with the providers' public-access terms (IHME GBD, World Bank, WHO, IARC/GLOBOCAN, Natural Earth) and FAIR principles; all sources are cited in the manuscript and in `data/README.md`.

## 4. Code Availability and Benchmarking

- **Manuscript section with code link:** Data and Code Availability statement (final submission) links to the repository below.
- **Where the code is made available:** **GitHub — https://github.com/xilin0506/PAHs** (analysis pipeline `code/`, reproduction guide `docs/REPRODUCTION.md`, pinned `requirements.txt`, dataset introduction `data/README.md`).
- **Benchmarks vs. state of the art:** No external ML benchmark applies to this domain problem. Equivalently, we benchmark: (i) 5 model families against each other under 3 identical validation protocols (Supplementary Table ML2); (ii) the panel fixed-effects regression as the statistical baseline (main text Table 2); (iii) the best model (MLP) is reported per validation scheme so reviewers can compare like-for-like.
- **☑ Scripts sufficient to reproduce the findings:** Yes — the full chain (exposure aggregation → outcome processing → panel build → FE regression → ML → XAI → sensitivity → main figures) is included, with numeric checkpoints (§14 of `docs/REPRODUCTION.md`, e.g. panel = 8,624 rows/196 countries; female adjusted β = 0.1135; MLP temporal R² = 0.811, RMSE = 0.380; fixed seed 20260731). The assembled supplementary materials are provided as final files under `supplement/`.
- **☑ Software implementation trainable/testable with new data:** Yes — the pipeline is file-driven: replacing the files in `data/raw/` (e.g., an updated GEMS release or GBD round) and re-running the numbered scripts regenerates features (`build/panel.py`), retrains and re-validates all models (`analysis/ml_models.py`), and re-computes explanations (`analysis/xai.py`) without code changes.

## 5. Data

### 5.1 Sources

**Are all data sources publicly available?** Yes — no exceptions.

| Source | Version / access | Role |
|---|---|---|
| GEMS v8.1 PAH emissions (SUSTech) | v8.1; accessed 2025 | Exposure (40 PAHs, sector-level, 1980–2021) |
| IHME Global Burden of Disease | GBD 2023 release; accessed 2025 | Outcome ASIR (+ ASMR/DALY for sensitivity) |
| World Bank WDI | 2025 download | GDP-PPP, urbanisation, PM2.5, overweight, smoking |
| WHO GHO | API access 2025 | UHC service-coverage index |
| GLOBOCAN (IARC) | 2024 release | External cross-validation of ASIR (SEN-11) |
| Natural Earth | 1:110m v5 | Country boundaries for mapping |

**Potential biases and mitigation:** (i) *Exposure misclassification* — country-level total emissions are an ecological proxy for population exposure; mitigated by TEF-weighting 40 compounds and testing alternative exposure definitions (BaP-only, methyl-PAH, 40-compound total) and lag windows 0–5/5–10/15–20; a robustness run excludes countries with unreliable exposure estimates. (ii) *Outcome modelling bias* — GBD estimates are model-based, and cancer-registry coverage varies by income; mitigated by using the same standardised GBD series for all countries and cross-validating against GLOBOCAN 2024 (SEN-11). (iii) *Missing-data bias* — low-income countries lack covariates; the complete-case panel (196 of 204 countries) may under-represent them; we document coverage in `coverage_matrix.csv` and report descriptive statistics (Supplementary Table G3).

### 5.2 Data Cleaning

- **Where described:** manuscript Methods (Data sources & exposure construction) and, in code, `code/build/outcome_asir.py` (outcome filters: incidence/age-standardised/rate; Chinese-to-ISO3 country mapping), `code/build/panel.py` (lag windows, log transforms, merging), with the full chain documented in `docs/REPRODUCTION.md`.
- **How much data was removed:** from 8,976 candidate country-year-sex rows (204 countries × 22 years × 2 sexes), 382 rows (4.3%) lacking either the outcome or exposure were dropped, leaving the analysis panel of 8,624 rows (196 countries). No imputation of the outcome or exposure; covariate gaps were not used to drop rows.
- **Multi-source combination issues:** all sources were harmonised to ISO3 country codes (including a Chinese-name mapping for the IHME file), years aligned to the analysis window with explicit lag construction (t−15…t−10 means), units checked (Mg emissions; rates per 100,000), and merge completeness documented row-by-row in `coverage_matrix.csv` (5,060 country-years with has_pah/has_asir/has_covariates flags).

### 5.3 Data Splitting

**Method (chosen to mimic anticipated real-world use — predicting countries/years not seen in training):**

1. **Country-grouped cross-validation** — outer 5-fold `GroupKFold` grouped by country (a country never appears in both training and test), inner 3-fold grid search for hyper-parameters;
2. **Temporal hold-out (primary)** — train ≤ 2016, test ≥ 2017, mimicking forward prediction;
3. **Leave-one-continent-out** — geographic transferability check.

**Does the splitting avoid data leakage?** Yes. (i) Grouped splits keep every country wholly in train or test; the temporal split separates years. (ii) All preprocessing (StandardScaler) is fit within training folds only, via scikit-learn `Pipeline`. (iii) Identifiers and the outcome (`iso3`, `country_name`, `cases`, `asir`) are hard-blacklisted from features (asserted in code). (iv) The lag construction uses only exposure years strictly before the outcome year.

## 6. Model Assessment

Regression metrics. Values for the **best-performing model (MLP) under the primary temporal hold-out** and all 5 models × 3 schemes are in Supplementary Table ML2 (repository: `supplement/tables/`).

| Metric | Value (MLP, temporal hold-out) |
|---|---|
| MSE | 0.144 |
| MAE | 0.286 |
| RMSLE | not reported — the target is already log-transformed (log ASIR); RMSE in this space (0.380) is the log-domain equivalent |
| R-squared | **0.811** |
| Adjusted R-squared | not applicable to CV/hold-out evaluation |

Cross-model comparison (temporal hold-out): MLP R²=0.811/RMSE=0.380 > XGBoost 0.751/0.436 > LightGBM 0.735/0.450 > RandomForest 0.603/0.551 > ElasticNet 0.495/0.621. Additional custom metric: **Spearman rank correlation** 0.903 (MLP, temporal) — reported because ranking country burden is policy-relevant.

**References:** checklist adapted from Artrith et al., *Nat. Chem.* 13, 505–508 (2021), https://doi.org/10.1038/s41557-021-00716-z (Wiley CC-BY checklist).
