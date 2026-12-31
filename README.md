# County emergency-care capability gaps in China

Analysis code and public county-level results for the manuscript:

**Specialty-certification-weighted accessibility and county-level capability gaps in prehospital emergency care in China: a cross-sectional spatial study**

## What is public

- `src/core/`: the v10 analysis pipeline, including capability weighting, Gaussian two-step floating catchment area computation, county aggregation, sensitivity analyses, validation and figure-generation scripts.
- `src/validate_open_results.py`: a database-independent check that recomputes the headline population and county results from the public county table.
- `results/county_capability_v7.csv`: 2,848 analysis units with general emergency accessibility, certified-specialty uplift, regional classification and management typology. The filename preserves the internal pipeline version; the content corresponds to manuscript data version v10.
- `results/`: tabular provincial, inequality, sensitivity and validation outputs. Generated result figures and maps are intentionally excluded.
- `docs/`: data dictionary and data-source documentation required to understand and reproduce the analysis.

No individual-level patient data were used or generated.

## What is not redistributed

The commercial hospital roster, raw hospital points of interest, hospital-level geocoding table, proprietary or restricted input files, local PostgreSQL databases and credentials are not included. Hospital-level supply tables are also withheld because they can disclose the licensed roster. Public sources are linked in `docs/DATA_SOURCES.md`; derived county-level results are supplied instead.

Generated result figures, charts and maps are not hosted in this repository. Their source-code scripts remain available so that users can regenerate them locally from independently obtained inputs. Manuscript-writing, reference-management, typesetting and submission-generation code or auxiliary materials are also excluded. Only files necessary for data processing, analysis, validation and methodological reproduction are retained.

The complete spatial pipeline therefore requires users to obtain the input data independently and configure local paths. The open-data validation below reproduces the manuscript's headline results without those restricted inputs.

## Quick start: verify the public results

Requirements: Python 3.10 or later; pandas and numpy.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/validate_open_results.py
```

Expected checks:

- 2,848 analysis units;
- 781 counties and approximately 236.5 million residents (16.4%) with no detectable certified-specialty uplift;
- 625 counties and approximately 221.4 million residents with general emergency coverage but no certified-specialty uplift.

The script writes `results/open_validation_summary.json` and exits with `PASS` only when these checks succeed.

## Full-pipeline order

With independently obtained inputs and a local PostgreSQL/PostGIS installation, the main order is:

1. `s7_build_profile_v7.py`
2. `s7_build_supply_v7.py`
3. `s7_run_engines_v7.py` and `s7_run_engines_v7_radius.py`
4. `s7_county_aggregate_v7.py`
5. `s7_l2_validation_v7.py`
6. `s7_figures_v7.py`, `s7_maps_v7.py`, `s7_provincial_v7.py`

Set `PGPASSWORD` for the local database and `RESTRICTED_DATA_ROOT` for independently obtained inputs. `PIPELINE_LIB` is needed only for map rendering. Never commit these values or the corresponding data.

## Analytical definitions

- General emergency supply (L0): departmental evidence determines inclusion; hospital level determines weight (tertiary 0.8, secondary 0.5, primary 0.3).
- Certified-specialty uplift (L1): national key-specialty weight 1.4 and provincial weight 1.2. Construction and confirmed projects have equal weight in the main analysis.
- Main catchment: 60-minute-equivalent Gaussian decay; 48- and 72-minute alternatives are sensitivity analyses.
- `critical_uplift = A_crit - A_general`. Values <= 1e-15 are treated as no detectable uplift to avoid floating-point dust.
- No detected uplift is not equivalent to an absence of clinical treatment capability.
- Zhejiang, Hebei, Sichuan and Guangdong are marked as roster-incomplete upper-bound estimates; sparse counties require caution because of small population denominators.

## Licensing

Code is released under the MIT License. Derived county-level tables are released under CC BY 4.0. Third-party input licenses remain with their respective providers.
