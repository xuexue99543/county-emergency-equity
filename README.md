# County emergency-care capability gaps in China — v11

Minimal analysis code and public county-level results for a cross-sectional spatial study of specialty-certification-weighted accessibility. Version 1.1.0 repairs the paired evidence-missing estimand and preserves the distinction between grid-resident and county-classified population estimands. It supersedes the numerical results in v1.0.0 without replacing that release or its audit history.

## What is public

- `src/core/`: data-processing, Ga2SFCA, aggregation, sensitivity and validation code. Figure/map rendering, manuscript-writing, reference-management, typesetting, submission-generation and manuscript-metric assembly code are excluded.
- `src/test_v11.py`: eight deterministic tests using only synthetic inputs and the public county tables; no restricted input or test skip is required.
- `src/validate_open_results.py`: database-independent arithmetic and cross-table assertions on the public v11 tables.
- `results/`: derived county, grid-coverage summary, inequality, scenario, external-validation and Thousand-County tables. Hospital-level supply tables are not public.
- `docs/DATA_DICTIONARY.md`: definitions and the mandatory distinction between grid-resident coverage and county-classified population.

No individual-level patient data were used or generated. Commercial roster/POI data, geocoding tables, database dumps and credentials are not redistributed.

## Quick start: clean-environment open validation

Python 3.13 was used for the validated environment. All direct dependencies, including `libpysal`, `esda`, `scikit-learn`, and `tabulate`, are pinned in `requirements.txt`.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m unittest -v src/test_v11.py
python src/validate_open_results.py
```

The validator checks the unfiltered 2,848-row count, unique county codes, the uplift identity, EPS-based four-type assignment and sums, grid-coverage aliases and bounds, national/region/province/county consistency, specialty totals, all scenario summaries, nonnegative paired uplift, paired flip/rho and typology migration, paired Gini/Theil arithmetic, and the single Thousand-County 2×2/OR/Fisher/CI result. It writes `results/open_validation_summary_v11.json`.

The eight tests must report `Ran 8 tests` and `OK`, with no skipped tests. The validator must report `PASS: v11 open-data checks`; rerunning it must leave `results/open_validation_summary_v11.json` byte-for-byte unchanged.

Key checks include B1 grid-resident general/combined/uplift/no-uplift populations of 1,385,762,232.14 / 1,388,016,970.82 / 1,000,914,933.66 / 436,872,046.65, plus 781 county-classified no-uplift counties (236,514,047.85 residents), of whom 625 counties (221,414,558.53 residents) have positive general accessibility. The paired evidence-missing analysis has 0 flips, Spearman rho 0.9980397595872235, Gini 0.6448030222307060 and Theil 0.7754745065212052 (last-bit floating-point differences may occur across implementations).

Its PASS scope is **derived public table arithmetic and cross-table consistency**, not an independent rerun of restricted hospital-level spatial inputs.

## Restricted full-pipeline layout

Set `RESTRICTED_DATA_ROOT` to an independently obtained input/output directory and `PGPASSWORD` through the existing environment only when running the restricted pipeline. Never commit either value or the underlying data. Neither variable is needed for the open tests or open validator.

```text
RESTRICTED_DATA_ROOT/
  raw/
    worldpop_chn_2020_1km_grid.csv
    key_specialty/
    qianxian/qianxian_hospitals.csv
  results/
    grid_county_map.csv
    frozen v7 supply/grid inputs and new v11 outputs
```

There is no internal project-directory name in the path logic. All restricted inputs and generated spatial outputs use this root. Public derived tables are copied separately into this repository's `results/` directory.

Run from `src/core/` in this order:

1. `s7_build_profile_v7.py`, `s7_build_supply_v7.py`
2. `s7_run_engines_v7.py`, `s7_run_engines_v7_radius.py`
3. `s5_v11_prepare_supplies.py`, `s5_v11_run_engines.py`
4. `s5_v11_analyze.py`, `s5_v11_spatial_audit.py`
5. `s7_l2_validation_v7.py` (compatibility checker only; its unpaired v7 evidence calculation is retired)

The full pipeline cannot be rerun from this repository alone because licensed hospital rosters, POI coordinates, raw population grids and some source inputs are not redistributed. Source-category documentation is not a complete batch-level provenance archive. `results/flow_evidence_status_v11.csv` retains pending source/evidence items; no claim of complete hospital-inclusion flow or specialty-missingness denominators is made.

## Analytical definitions and repairs

- L0 grade weights: tertiary 0.8, secondary 0.5, primary 0.3. Main L1 weights: national 1.4, provincial 1.2; construction and confirmed projects have equal status weights.
- Catchments are **48/60/72-km great-circle** Gaussian catchments, not measured ambulance travel times.
- EPS is exactly `1e-15` throughout. `critical_uplift = A_crit - A_general`.
- `cover_general`, `cover_crit`, and `cover_any_sp` are true grid-resident population shares. County typology uses whole-county population only as a separate county-classified estimand.
- Evidence-missing L0 and combined use exactly the same rows and coordinates; certification-only placeholders have zero L0 weight. The old unpaired rho=0.46 and 26.8% flip are withdrawn and never regenerated as valid evidence.
- Sensitivity scenarios include equal L1 tier weights (both 1.3), alternative L0 weights (1.0/0.6/0.4), nested reweighting excluding certification-only entrants, paired 48/60/72-km catchments, paired high-precision locations, and exclusion of Zhejiang/Hebei/Sichuan/Guangdong.
- All-eligible Spearman correlations use average ranks with zero ties retained; double-positive correlations are sensitivity analyses with reported n.
- Thousand-County validation uses five fixed name mappings, a single 2×2 table, OR, Woolf 95% CI, and two-sided Fisher exact p. It is exploratory and associational.
- Incomplete-roster upper bounds apply only to omitted L1 listings with other inputs fixed, not to every source of uncertainty.

## Licensing

Code: MIT. Derived county-level tables: CC BY 4.0. Third-party input licenses remain with their providers.
