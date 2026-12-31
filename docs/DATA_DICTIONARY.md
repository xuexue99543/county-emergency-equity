# County-level data dictionary (v11/v12)

Primary v12 files: `results/county_capability_v12_lambda_{0p00,0p25,0p50,0p75,1p00}.csv`, each containing the same 2,848 county-level analysis units. `results/county_capability_v11.csv` remains the frozen v11 main comparator.

All binary accessibility and uplift rules use **EPS = 1e-15**. Two estimands are deliberately separate:

1. **Grid-resident estimand:** population on each 1-km grid whose grid-level score exceeds EPS, aggregated over grids. This is the meaning of every `cover_*`, `grid_pop_*`, and `grid_share_*` field. Only geographic summaries are released; cell-level grid files are not public.
2. **County-classified estimand:** the entire population of a county assigned to a class from its population-weighted county mean scores. This is the meaning of `typology`, `county_classified_*`, and the county typology tables; it is not resident-level coverage.

## County table fields

| Field | Meaning |
|---|---|
| scenario, lambda | v12 scenario identifier and construction weight; lambda is 0, 0.25, 0.50, 0.75 or 1 |
| county_code | County-level administrative code, retained as text and unique within each scenario |
| county_name, name, city, province | Administrative labels from the analysis boundary source |
| pop | WorldPop-derived resident population within the analysis unit |
| A_cardiology … A_emergency_medicine | County population-weighted mean specialty combined accessibility |
| L0_cardiology … L0_emergency_medicine | County population-weighted mean specialty L0-only accessibility, fixed across lambda |
| A_stroke, A_tert | Independent stroke-center and tertiary-hospital comparators |
| grid_pop_cover_cardiology … grid_pop_cover_emergency_medicine | Population on grids where that specialty's combined accessibility exceeds EPS |
| cover_cardiology … cover_emergency_medicine | Previous field divided by county population (true within-county grid-resident share) |
| grid_pop_general_cover_* , general_cover_* | Fixed paired-L0 specialty grid-resident covered population and share |
| A_general | Mean of the six county L0 specialty scores |
| A_crit | Mean of the six county combined specialty scores (combined/certification-weighted accessibility) |
| critical_uplift | `A_crit - A_general`; values <= EPS denote no detectable county-mean uplift |
| grid_pop_general | Population on grids where the six-specialty mean L0 score exceeds EPS |
| grid_pop_combined | Population on grids where the six-specialty mean combined score exceeds EPS |
| grid_pop_uplift | Population on grids where combined minus L0 exceeds EPS |
| grid_pop_no_uplift | County mapped population minus `grid_pop_uplift` |
| grid_pop_any_specialty | Population on grids where any combined specialty score exceeds EPS |
| grid_share_* | Corresponding `grid_pop_*` divided by county population |
| cover_general | Alias of `grid_share_general` |
| cover_crit | Alias of `grid_share_combined` |
| cover_any_sp | Alias of `grid_share_any_specialty`; a continuous population share, not a county 0/1 flag |
| area_km2, pop_density | Analysis-unit area and population per square kilometre |
| region | East/Central/West/Northeast/Other analysis region; Other contains two counties |
| typology | `dual_covered`, `general_covered_critical_beyond`, `dual_beyond`, or `critical_only` from county means using EPS |

## v12 lambda construction and audits

For build occurrences only, `w_build(lambda) = max(L0, lambda * L1_full)`, where full L1 is 1.4 for national and 1.2 for provincial records. Confirmed and general-only occurrences are unchanged. Every main occurrence remains present; at lambda 0 a build-only occurrence with L0=0 has zero weight rather than being removed. Lambda 1 returns main weights. Grid endpoint checks use `rtol=1e-12, atol=1e-18`, so small floating-point last-bit differences are not described as bitwise zero.

- `supply_construction_v12.csv`: aggregate occurrence counts by specialty and status, positive-L0 counts, zero-L0 build-only counts and duplicate-key counts. It contains no facility identifiers or coordinates.
- `construction_source_records_v12.csv`: eligible source-record counts by specialty/status/tier. Source records (456 build, 902 confirmed) differ from main engine occurrences (405 build, 865 confirmed).
- `supply_weight_audit_v12.csv`: aggregate weights and conservation checks by specialty/lambda; no hospital-level weights are released.
- `supply_construction_v12.json`: construction rule, lambda values, weights and source/occurrence-scope metadata.
- `grid_audit_v12.csv`, `endpoint_validation_v12.json`: aggregate endpoint differences, tolerance-based mismatch counts and cell-wise monotonicity audit results, not cell-level data.
- `analysis_manifest_v12.json`, `repair_headline_v12.json`: estimands, lambda values, endpoint tolerance, scenario headlines and interpretation notes.

## v12 scenario and summary outputs

- `scenario_summary_v12.csv`: five lambda rows with both county-classified and grid-resident estimands, continuous-uplift Spearman, combined-score Spearman, flips and changes from the previous lambda. `spearman_A_crit_vs_main` is only combined-score rank stability, not uplift robustness.
- `scenario_geographic_v12.csv`: national, region and province summaries for each lambda.
- `specialty_scenario_summary_v12.csv`: six specialties by five lambdas, including population-weighted combined/general/uplift scores, positive counties, grid-resident coverage and minimum county combined-minus-general.
- `grid_specialty_coverage_v12.csv`: specialty grid-resident coverage at national, region, province and county levels; despite the historical filename, it contains no individual grid key or cell coordinate.
- `within_county_coverage_distribution_v12.csv`: unweighted-county and population-weighted quantiles of within-county coverage shares.
- `county_typology_v12.csv`: county-classified population by type and geography, explicitly separate from grid coverage.
- `typology_migration_v12.csv`: 4×4 county-type transitions from lambda=1 main to each lambda scenario.
- `inequality_v12.csv`: population-weighted Gini, Theil, between/within-region decomposition and between-region share for three composite and six specialty measures per lambda.
- `open_validation_summary_v12.json`: deterministic output of the public validator.

At lambda 0.75, county classes and flips match lambda=1 main, but grid no-uplift is 436,872,720.40 versus 436,872,046.65, a difference of 673.75 residents. The two rows must not be described as completely identical.

## Retained v11 outputs

The v11 county, scenario, geographic, typology, inequality, specialty-coverage, external-validation and Thousand-County tables remain public for regression and independent reuse. `county_evidencemiss_paired_v11.csv` is the repaired paired evidence-missing table; its 0 flips and rho=0.9980397595872235 are unchanged in v12. `qianxian_validation_v11.csv` contains one 2×2 implementation with five county-name fixes, OR, Woolf 95% CI and two-sided Fisher exact p.

`critical_uplift` is a modelled recognised-specialty supply difference, not an individual patient's clinical access, treatment quality, 24-hour staffing, or outcome. Positive county composite scores can be contributed by only one specialty. County classes are model-based screening candidates for local verification, not direct intervention targets.
