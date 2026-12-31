# County-level data dictionary

File: `results/county_capability_v7.csv`

| Field | Meaning |
|---|---|
| county_code | County-level administrative code; retained as text |
| county_name, name, city, province | Administrative labels from the analysis boundary source |
| pop | WorldPop-derived resident population within the analysis unit |
| A_cardiology … A_emergency_medicine | Specialty-specific accessibility under the main weighting framework |
| L0_cardiology … L0_emergency_medicine | General-base-only accessibility by specialty |
| A_stroke | Accessibility based on the independent stroke-center source |
| A_tert | Tertiary-hospital comparator accessibility |
| cover_cardiology … cover_emergency_medicine | Population shares with non-zero specialty accessibility |
| A_general | Population-weighted mean general emergency accessibility across the six specialties |
| A_crit | Population-weighted mean accessibility after certified-specialty uplift |
| critical_uplift | `A_crit - A_general`; values <=1e-15 denote no detectable uplift |
| cover_crit | Population share with non-zero critical accessibility |
| cover_any_sp | Population share with any included specialty accessibility |
| cover_general | Population share with general emergency accessibility |
| area_km2 | Analysis-unit area |
| pop_density | Population per square kilometre |
| region | East/Central/West/Northeast/Other analysis region |
| typology | `dual_covered`, `general_no_uplift`, `dual_beyond`, or `critical_only` according to the two-layer rule |

`critical_uplift` is a measure of recognised specialty supply in the spatial model, not a direct measure of clinical outcomes or treatment availability for an individual patient. Ratios in very sparsely populated counties should not be interpreted as precise absolute capability levels.
