# County emergency-care capability gaps in China — v12

Minimal analysis code and public county-level results for a cross-sectional spatial study of specialty-certification-weighted accessibility. Version 1.2.0 adds the construction-project weight gradient while retaining the v1.1.0 paired evidence-missing repair and the distinction between grid-resident and county-classified population estimands. Earlier releases and their audit history remain available separately.

## What is public

- `src/core/`: data-processing, Ga2SFCA, aggregation, sensitivity, construction-gradient and validation code. Figure/map rendering, manuscript-writing, reference-management, typesetting, submission-generation and manuscript-metric assembly code are excluded.
- `src/test_v11.py`: the original eight deterministic v1.1.0 regression tests.
- `src/test_v12.py`: fifteen synthetic and public-table tests for the lambda gradient, including threshold, endpoint, monotonicity, fairness, flips/rho and regression checks. Neither test module requires restricted data or skips a test.
- `src/validate_open_results.py` and `src/validate_v12_open_results.py`: database-independent arithmetic and cross-table validators for the public v11 and v12 tables.
- `results/`: derived county, geographic, specialty-coverage summary, inequality, typology, migration, validation and aggregate supply/source-audit tables. Hospital-level supply and occurrence tables and cell-level accessibility grids are not public.
- `docs/DATA_DICTIONARY.md`: field definitions, lambda construction and the mandatory distinction between grid-resident coverage and county-classified population.

No individual-level patient data were used or generated. Commercial roster/POI data, geocoding tables, raw population grids, database dumps and credentials are not redistributed. Generated figures are not part of this release.

## Quick start: clean-environment open validation

Python 3.13 was used for the validated environment. All direct dependencies are pinned in `requirements.txt`.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m unittest -v src/test_v11.py
python -m unittest -v src/test_v12.py
python src/validate_open_results.py
python src/validate_v12_open_results.py
```

The v11 and v12 test commands must report `Ran 8 tests` and `Ran 15 tests`, respectively, both with `OK` and no skips. The validators must report `PASS: v11 open-data checks` and `PASS: v12 open-data checks`. They write deterministic `open_validation_summary_v11.json` and `open_validation_summary_v12.json` files.

The v12 validator independently checks all five 2,848-row county tables, coverage aliases and bounds, county and geographic sums, specialty and grid-coverage summaries, quantiles, Gini/Theil and regional decomposition, four-type assignment and migration, continuous-uplift and combined-score Spearman correlations, flips, endpoint audits, aggregate supply conservation and source/occurrence counts. Its PASS scope is **derived public table arithmetic and cross-table consistency**, not an independent rerun of restricted hospital-level spatial inputs.

## v12 construction-project weight gradient

For each specialty, lambda is one of **0, 0.25, 0.50, 0.75 and 1**. Only occurrences classified as construction (`build`) vary:

```text
w_build(lambda) = max(L0, lambda * L1_full)
L1_full = 1.4 (national) or 1.2 (provincial)
```

Confirmed and general-only occurrences retain their main weights at every lambda. The paired general/L0 side is fixed across scenarios and uses exactly the same occurrence set, order, coordinates and population grid as the combined side. At lambda 0, construction-only occurrences with L0=0 remain present with zero weight. Lambda 0 is the confirmed-only-plus-build-L0 endpoint; lambda 1 returns the full main weights. Grid endpoint agreement is assessed with `rtol=1e-12, atol=1e-18`, not a claim of bitwise zero differences.

Source-eligible roster records and engine occurrences are different units. The source audit contains **456 build + 902 confirmed = 1,358 eligible source records**; the frozen main occurrence audit contains **405 build + 865 confirmed** among 15,587 occurrences, of which **15,425** have positive L0. Duplicate occurrences are retained rather than collapsed.

### Two estimands and headline values

- **County-classified population:** the whole population of each county is assigned from its population-weighted mean scores and EPS=1e-15.
- **Grid-resident population:** residents on grid cells whose scores exceed EPS are summed and then aggregated to counties or other geographies. These are not interchangeable estimands.

| lambda | County-classified no-uplift population | Grid-resident no-uplift population | Uplift flips vs main | Continuous-uplift Spearman vs main |
|---:|---:|---:|---:|---:|
| 0 | 540,232,157.49 | 695,410,458.15 | 608 | 0.7577347613 |
| 0.25 | 464,439,711.88 | 639,060,559.35 | 457 | 0.8293741048 |
| 0.50 | 426,892,923.22 | 602,611,374.75 | 394 | 0.8606005931 |
| 0.75 | 236,514,047.85 | 436,872,720.40 | 0 | 0.9874017535 |
| 1 | 236,514,047.85 | 436,872,046.65 | 0 | 1.0000000000 |

At lambda 0, 1,389 counties are no-uplift and grid no-uplift is 695,410,458.15 residents. At lambda 0.75, county classes and flips match main, but grid no-uplift remains **673.75 residents higher** than at lambda 1. `spearman_A_crit_vs_main` describes **combined-score rank stability only**; it is not evidence of uplift robustness. Uplift robustness is assessed with continuous-uplift Spearman and flips.

The lambda=1 county table agrees with the v11 main within the declared tolerance. The v11 B2 paired evidence-missing result remains 0 flips with Spearman rho 0.9980397595872235.

## Restricted full-pipeline layout

Set `RESTRICTED_DATA_ROOT` to an independently obtained input/output directory and `PGPASSWORD` through the existing environment only when running the restricted pipeline. Never commit either value or the underlying data. Neither variable is needed for open tests or validators.

```text
RESTRICTED_DATA_ROOT/
  raw/
    worldpop_chn_2020_1km_grid.csv
    key_specialty/key_specialty_all_v10.csv
    qianxian/qianxian_hospitals.csv
  results/
    grid_county_map.csv
    frozen v7 supply/grid inputs and frozen v11 comparator
```

Run from `src/core/` in this order when all licensed/restricted inputs are independently available:

1. `s7_build_profile_v7.py`, `s7_build_supply_v7.py`
2. `s7_run_engines_v7.py`, `s7_run_engines_v7_radius.py`
3. `s5_v11_prepare_supplies.py`, `s5_v11_run_engines.py`, `s5_v11_analyze.py`, `s5_v11_spatial_audit.py`
4. `s5_v12_prepare_supplies.py`, `s5_v12_run_engines.py`, `s5_v12_analyze.py`
5. `s7_l2_validation_v7.py` (compatibility checker only; its unpaired v7 evidence calculation is retired)

The full pipeline cannot be rerun from this repository alone because licensed hospital rosters, POI coordinates, raw population grids and some source inputs are not redistributed. Source-category documentation is not a complete batch-level provenance archive. `results/flow_evidence_status_v11.csv` retains pending source/evidence items; no claim of complete hospital-inclusion flow or specialty-missingness denominators is made.

## Other analytical definitions

- L0 grade weights: tertiary 0.8, secondary 0.5, primary 0.3. Main L1 weights: national 1.4, provincial 1.2.
- Catchments are **48/60/72-km great-circle** Gaussian catchments, not measured ambulance travel times; the v12 gradient uses the 60-km main catchment.
- `critical_uplift = A_crit - A_general`; EPS is exactly `1e-15` throughout.
- Gini is population weighted with Lorenz origin (0,0); Theil includes all regions, including the two counties classified as Other. Values below -EPS are rejected and only EPS-sized negative numerical dust is set to zero.
- Evidence-missing L0 and combined use identical rows and coordinates. The withdrawn unpaired rho=0.46 and 26.8% flip are not regenerated as valid evidence.
- Thousand-County validation is exploratory and associational, with one 2×2 table, OR, Woolf 95% CI and two-sided Fisher exact p.

## Licensing

Code: MIT. Derived county-level tables: CC BY 4.0. Third-party input licenses remain with their providers.
