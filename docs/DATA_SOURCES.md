# Data sources and redistribution status

| Input/output | Role | Public repository status | Source or access condition |
|---|---|---|---|
| County capability tables | Public derived outputs | Included | `results/county_capability_v11.csv` and five `results/county_capability_v12_lambda_*.csv` files |
| Provincial, inequality, specialty, scenario, typology, migration and validation tables | Public derived outputs | Included | `results/`; v12 `grid_specialty_coverage` is aggregated by geography, not cell-level data |
| Aggregate v12 supply/source and endpoint audits | Public derived counts, weight sums and audit metadata | Included | `results/*_v12.csv/json`; no facility identifiers, hospital weights or cell-level values |
| WorldPop China 2020 1-km UN-adjusted population count | Population denominator | Not redistributed | WorldPop, DOI: https://doi.org/10.5258/SOTON/WP00671; dataset page: https://hub.worldpop.org/geodata/summary?id=34879 |
| National Stroke Center Platform hospital list | External cross-source validation | Not redistributed | https://csp.ncmi.cn/ |
| National and provincial key-specialty rosters | L1 capability evidence | Processing code included; raw compilation not redistributed | Official government public notices |
| 2024 hospital roster | Hospital names, types, levels and departmental evidence | Not redistributed | Commercial secondary compilation; licensed for the current study, no redistribution right |
| Hospital points of interest | Hospital coordinates | Not redistributed | Independently obtained location data; redistribution not authorized |
| Local travel-time matrix and county geometries | Spatial computation | Not redistributed | Users must independently configure equivalent licensed/public inputs |
| Thousand-County Project policy | Policy association analysis | Link only | https://www.gov.cn/zhengce/zhengceku/2021-11/04/content_5648771.htm |
| Prehospital emergency-care guiding opinions | Policy context | Link only | https://www.nhc.gov.cn/yzygj/c100068/202009/0e8bdf2cf2c7414e8e29254d2ac2d1c5.shtml |

No patient-level records, patient identifiers, database credentials or licensed raw hospital files are present in this repository. Thirty hospital-level v12 supply files, six paired-L0 supply files, thirty cell-level v12 accessibility grids and the hospital-level occurrence audit are deliberately excluded. Only aggregate supply/source counts and weight-conservation summaries are released.

## Provenance and workflow limits

This table documents source categories and redistribution rights; it is not a complete batch-level archive of every institution notice, publication date, URL and access date. Commercial provider/version details and raw acquisition files are withheld where redistribution is not authorized. The public release therefore supports independent validation of the derived tables, not unrestricted reconstruction of the hospital-level pipeline. Pending evidence-flow items remain explicit in `results/flow_evidence_status_v11.csv`.

The v12 source audit reports 456 build and 902 confirmed eligible source records (1,358 total). These are source-record counts, not the 405 build and 865 confirmed main engine occurrences. The public tables permit checking this accounting and downstream arithmetic but do not expose the underlying roster rows or occurrence-level data.
