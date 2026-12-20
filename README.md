# Global PAH Emissions and Thyroid Cancer Incidence — Code & Data Package

Country-year-sex panel study (2000–2021) linking **global PAH emissions exposure**
(GEMS v8.1, 40 compounds, TEF-weighted benzo(a)pyrene equivalents) to **thyroid cancer
age-standardised incidence rates** (IHME GBD 2023), with two-way fixed-effects panel
regression, machine-learning prediction (5 models × 3 validation schemes) and
explainable AI (SHAP / ALE).

## Repository layout

```
├── scripts/          # All analysis scripts, run in numeric order (00_config first)
├── data/
│   ├── raw/          # Public source data (see data/README.md; GEMS csv/ excluded, re-downloadable)
│   └── derived/      # Script-generated intermediate data (panel = entry point for all analyses)
├── docs/
│   ├── 09_可复现工作流.md   # Full reproduction guide: steps, checks, parameters (Chinese)
│   └── ML_Reporting_Checklist_Responses.md  # Wiley ML data reporting checklist responses
├── requirements.txt  # Pinned Python environment (3.12)
└── data/README.md    # Dataset-by-dataset introduction: sources, units, row counts, lineage
```

## Quick start

```bash
python -m pip install -r requirements.txt
# Fast track (recommended): all derived data are included, start from the panel build
python scripts/03_build_panel.py
python scripts/07_fe_adjusted.py      # FE regression + RCS  (female beta=0.1135, p<0.001)
python scripts/11_ml_models.py        # 5 models x 3 validations (best: MLP, temporal R2=0.811)
# ... full 11-step chain in docs/09_可复现工作流.md
```

To rebuild exposure from the 1,680 GEMS source CSVs (mode A), first run
`python scripts/23_gems_download.py` (GEMS account token required — the shared script
has credentials removed) or `bash data/raw/gems/download_files.sh`, then
`24_gems_exposure.py` and `25_gems_exposure_split.py`.

## Reproducibility

- Fixed random seed `20260731` everywhere; grouped cross-validation by country;
  temporal hold-out (train ≤2016, test ≥2017); scalers fit on training folds only.
- Numeric checkpoints (row counts, betas, ML metrics) are listed in
  `docs/09_可复现工作流.md` §7 for verification.

## License / citation

Data sources (GEMS, IHME GBD 2023, World Bank WDI, WHO GHO, GLOBOCAN 2024, Natural
Earth) remain under their own terms; see `data/README.md` for provenance and citation
details.
