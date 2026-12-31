# County-level data dictionary (v11)

Primary file: `results/county_capability_v11.csv` (2,848 county-level analysis units).

All binary accessibility and uplift rules use **EPS = 1e-15**. Two estimands are deliberately separate:

1. **Grid-resident estimand:** population on each 1-km grid whose grid-level score exceeds EPS, aggregated over grids. This is the meaning of every `cover_*`, `grid_pop_*`, and `grid_share_*` field.
2. **County-classified estimand:** the entire population of a county assigned to a class from its population-weighted county mean scores. This is the meaning of `typology` and `county_typology_v11.csv`; it is not resident-level coverage.

| Field | Meaning |
|---|---|
| county_code | County-level administrative code, retained as text and unique |
| county_name, name, city, province | Administrative labels from the analysis boundary source |
| pop | WorldPop-derived resident population within the analysis unit |
| A_cardiology … A_emergency_medicine | County population-weighted mean specialty combined accessibility |
| L0_cardiology … L0_emergency_medicine | County population-weighted mean specialty L0-only accessibility |
| A_stroke, A_tert | Independent stroke-center and tertiary-hospital comparators |
| grid_pop_cover_cardiology … grid_pop_cover_emergency_medicine | Population on grids where that specialty's combined accessibility exceeds EPS |
| cover_cardiology … cover_emergency_medicine | Previous field divided by county population (true within-county grid-resident share) |
| A_general | Mean of the six county L0 specialty scores |
| A_crit | Mean of the six county combined specialty scores (combined/certification-weighted accessibility) |
| critical_uplift | `A_crit - A_general`; values <= EPS denote no detectable county-mean uplift |
| grid_pop_general | Population on grids where the six-specialty mean L0 score exceeds EPS |
| grid_pop_combined | Population on grids where the six-specialty mean combined score exceeds EPS |
| grid_pop_uplift | Population on grids where combined minus L0 exceeds EPS |
| grid_pop_any_specialty | Population on grids where any combined specialty score exceeds EPS |
| grid_share_* | Corresponding `grid_pop_*` divided by county population |
| cover_general | Alias of `grid_share_general`; no longer copied from specialty combined coverage |
| cover_crit | Alias of `grid_share_combined` |
| cover_any_sp | Alias of `grid_share_any_specialty`; a continuous population share, not a county 0/1 flag |
| area_km2, pop_density | Analysis-unit area and population per square kilometre |
| region | East/Central/West/Northeast/Other analysis region |
| typology | `dual_covered`, `general_covered_critical_beyond`, `dual_beyond`, or `critical_only` from county means using EPS |

## Other public outputs

- `grid_specialty_coverage_v11.csv`: specialty grid-resident coverage at national, region, province, and county levels.
- `within_county_coverage_distribution_v11.csv`: unweighted-county and population-weighted quantiles of within-county coverage shares.
- `county_typology_v11.csv`: county-classified population by type, explicitly separate from grid coverage.
- `scenario_summary_v11.csv`, `scenario_geographic_v11.csv`, `inequality_v11.csv`: paired evidence-missing, weighting, nested, 48/60/72-km, high-precision, and roster-exclusion analyses.
- `external_validation_v11.csv`: all-eligible Spearman primary results, double-positive sensitivity results, n, zero/tie counts, and tie-aware lowest-quintile diagnostics.
- `qianxian_validation_v11.csv`: one implementation with five county-name fixes, 2×2 counts, OR, Woolf 95% CI, and two-sided Fisher exact p.

`critical_uplift` is a modelled recognised-specialty supply difference, not an individual patient's clinical access, treatment quality, 24-hour staffing, or outcome. Positive county composite scores can be contributed by only one specialty. County classes are model-based screening candidates for local verification, not direct intervention targets.
