# Global PAH Emissions and Thyroid Cancer Incidence — Code & Data Package

Country-year-sex panel study (2000–2021) linking **global PAH emissions exposure**
(GEMS v8.1, 40 compounds, TEF-weighted benzo(a)pyrene equivalents) to **thyroid cancer
age-standardised incidence rates** (IHME GBD 2023), analysed with two-way fixed-effects
panel regression, machine-learning prediction (5 models × 3 validation schemes) and
explainable AI (SHAP / ALE).

## Repository layout

```
├── code/                  # Analysis pipeline (execution order in docs/REPRODUCTION.md)
│   ├── config.py          # Shared configuration: paths, seed, lag windows, TEF, ML settings
│   ├── download/          # Public data acquisition (GEMS, World Bank, WHO UHC)
│   ├── build/             # Exposure, outcome and panel construction
│   ├── analysis/          # FE regression, ML, XAI, sensitivity analyses
│   └── figures/           # Exploratory figures and paper main figure
├── data/
│   ├── raw/               # Public source data (see data/README.md)
│   └── derived/           # Script-generated intermediate data (panel = entry point)
├── docs/
│   ├── REPRODUCTION.md    # Step-by-step reproduction guide with numeric checkpoints
│   └── ML_REPORTING_CHECKLIST.md  # Wiley ML research-data reporting checklist responses
├── supplement/            # Final supplementary materials (docx, tables, figures)
├── requirements.txt       # Pinned Python 3.12 environment
└── data/README.md         # Dataset-by-dataset introduction: sources, units, lineage
```

## Quick start

```bash
python -m pip install -r requirements.txt

# Fast track (recommended): all derived data are included — rebuild the panel and rerun
# the core analyses
python code/build/panel.py
python code/analysis/fe_regression.py      # FE regression + RCS (female beta = 0.1135, p < 0.001)
python code/analysis/ml_models.py        # 5 models x 3 validations (best: MLP, temporal R2 = 0.811)
```

The full 11-step chain — including rebuilding country-level exposure from the 1,680
GEMS source CSVs (mode A) — is described in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

> The 4 GB of raw sector-level GEMS CSVs are not stored in this repository.
> Re-download them with `code/download/gems.py` (GEMS account token required; the
> shared script has credentials removed) or `data/raw/gems/download_files.sh`.

## Reproducibility

- Fixed random seed `20260731`; cross-validation grouped by country; temporal hold-out
  (train ≤ 2016, test ≥ 2017); scalers fit on training folds only; identifier and
  outcome columns hard-blacklisted from features.
- Numeric checkpoints (row counts, regression coefficients, ML metrics) for verifying a
  reproduction are listed in [docs/REPRODUCTION.md](docs/REPRODUCTION.md) §7.

## Data sources

GEMS v8.1 (SUSTech) · IHME GBD 2023 · World Bank WDI 2025 · WHO GHO · GLOBOCAN 2024
(IARC) · Natural Earth 1:110m. All publicly available; provenance, units and row-count
validation for every dataset are documented in [data/README.md](data/README.md).
