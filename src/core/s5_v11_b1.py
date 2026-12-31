# -*- coding: utf-8 -*-
"""B1-only entry point: true grid-resident coverage and county classifications."""
import pandas as pd
from s5_v11_analysis_lib import (R, SPS, GridAggregator, geographic_summaries,
                                 specialty_coverage_rows)
from s5_v11_analyze import typology_rows, coverage_distribution


def main():
    agg = GridAggregator()
    d = agg.aggregate({s: f"grid_acc_v7_{s}_d60.csv" for s in SPS},
                      {s: f"grid_acc_v7_{s}_l0only.csv" for s in SPS})
    old = pd.read_csv(R / "county_capability_v7.csv", encoding="utf-8-sig",
                      dtype={"county_code": str}).set_index("county_code")
    d["A_stroke"] = d["county_code"].map(old["A_stroke"])
    d["A_tert"] = d["county_code"].map(old["A_tert"])
    d.to_csv(R / "county_capability_v11.csv", index=False, encoding="utf-8-sig")
    geo = pd.DataFrame(geographic_summaries(d, "main"))
    geo.to_csv(R / "b1_geographic_v11.csv", index=False, encoding="utf-8-sig")
    geo[geo["level"] == "region"].to_csv(R / "Table4_region_v11.csv", index=False, encoding="utf-8-sig")
    geo[geo["level"] == "province"].to_csv(R / "Table7_provincial_v11.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(specialty_coverage_rows(d, "main")).to_csv(
        R / "grid_specialty_coverage_v11.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(typology_rows(d, "main")).to_csv(
        R / "b1_county_typology_v11.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coverage_distribution(d)).to_csv(
        R / "within_county_coverage_distribution_v11.csv", index=False, encoding="utf-8-sig")
    print("PASS: B1 outputs", len(d), "counties", agg.n_grids, "mapped grids", flush=True)


if __name__ == "__main__":
    main()
