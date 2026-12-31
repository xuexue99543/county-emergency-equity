# -*- coding: utf-8 -*-
"""Aggregate and audit all five construction-weight scenarios."""
import json
import numpy as np
import pandas as pd
from s5_analysis_lib import (PROJECT, R, SPS, LAMBDAS, EPS, GridAggregator,
    scenario_name, scenario_summary, geographic_summaries, typology_rows,
    migration_rows, inequality_rows, coverage_distribution,
    specialty_coverage_rows, audit_grid_files)


def main_run():
    agg = GridAggregator()
    scenarios = {}
    for lam in LAMBDAS:
        print(f"AGGREGATE {scenario_name(lam)}", flush=True)
        df = agg.aggregate(lam)
        assert len(df) == 2848 and df["county_code"].is_unique
        df.to_csv(R / f"county_capability_{scenario_name(lam)}.csv",
                  index=False, encoding="utf-8-sig")
        scenarios[lam] = df

    main_df = scenarios[1.0]

    summaries, geo, typo, migration, ineq, coverage, specialty_coverage, specialty = [], [], [], [], [], [], [], []
    for lam in LAMBDAS:
        df = scenarios[lam]
        summaries.append(scenario_summary(df, lam, main_df))
        geo.extend(geographic_summaries(df, lam))
        typo.extend(typology_rows(df, lam))
        migration.extend(migration_rows(df, lam, main_df))
        ineq.extend(inequality_rows(df, lam))
        coverage.extend(coverage_distribution(df, lam))
        specialty_coverage.extend(specialty_coverage_rows(df, lam))
        for sp in SPS:
            delta = df[f"A_{sp}"] - df[f"L0_{sp}"]
            specialty.append({
                "scenario": scenario_name(lam), "lambda": lam, "specialty": sp,
                "population_weighted_A_combined": np.average(df[f"A_{sp}"], weights=df["pop"]),
                "population_weighted_A_general": np.average(df[f"L0_{sp}"], weights=df["pop"]),
                "population_weighted_A_uplift": np.average(delta, weights=df["pop"]),
                "combined_positive_counties": int((df[f"A_{sp}"] > EPS).sum()),
                "general_positive_counties": int((df[f"L0_{sp}"] > EPS).sum()),
                "combined_covered_population": df[f"grid_pop_cover_{sp}"].sum(),
                "general_covered_population": df[f"grid_pop_general_cover_{sp}"].sum(),
                "min_county_A_combined_minus_general": delta.min(),
            })

    summary_df = pd.DataFrame(summaries)
    up = summary_df["grid_uplift_population"].to_numpy()
    no = summary_df["grid_no_uplift_population"].to_numpy()
    summary_df["grid_uplift_population_change_vs_previous"] = np.r_[np.nan, np.diff(up)]
    summary_df["grid_no_uplift_population_change_vs_previous"] = np.r_[np.nan, np.diff(no)]
    assert np.all(np.diff(up) >= 0), "Grid uplift population is not nondecreasing"
    assert np.all(np.diff(no) <= 0), "Grid no-uplift population is not nonincreasing"
    assert (summary_df["general_flip_counties"] == 0).all()
    assert summary_df.loc[summary_df["lambda"] == 1, "uplift_flip_counties"].iloc[0] == 0

    summary_df.to_csv(R / "scenario_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(geo).to_csv(R / "scenario_geographic.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(typo).to_csv(R / "county_typology.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(migration).to_csv(R / "typology_migration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ineq).to_csv(R / "inequality.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coverage).to_csv(R / "within_county_coverage_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(specialty_coverage).to_csv(R / "grid_specialty_coverage.csv", index=False, encoding="utf-8-sig")
    specialty_df = pd.DataFrame(specialty)
    assert specialty_df["min_county_A_combined_minus_general"].min() >= -EPS
    specialty_df.to_csv(R / "specialty_scenario_summary.csv", index=False, encoding="utf-8-sig")

    grid_audit = audit_grid_files()
    grid_audit.to_csv(R / "grid_audit.csv", index=False, encoding="utf-8-sig")
    endpoint = {"grid_substantive_monotonic_violations": int(grid_audit["substantive_monotonic_violations"].sum()),
                "tolerance": {"substantive_EPS": EPS}}
    (R / "endpoint_validation.json").write_text(
        json.dumps(endpoint, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "eps": EPS, "counties": len(main_df), "mapped_grids": agg.n_grids,
        "raw_grid_rows": 10827239, "lambda_values": LAMBDAS,
        "critical_uplift": "A_combined - A_general with identical hospital occurrences, coordinates and population grid",
        "county_typology_estimand": "county-classified population",
        "grid_estimands": "resident population on mapped county grid cells above EPS",
        "spearman_A_crit_note": "combined-score rank stability; explicitly not uplift robustness",
        "spearman_uplift_note": "continuous critical_uplift versus lambda=1 main",
        "gini": "population weighted; Lorenz includes (0,0); x<-EPS rejected; only EPS-sized negative dust set to zero",
        "theil": "national total and region between/within decomposition",
        "database_access": False, "online_data_access": False,
    }
    (R / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (R / "repair_headline.json").write_text(
        json.dumps({"scenarios": summaries, "endpoint_validation": endpoint}, ensure_ascii=False,
                   indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)),
        encoding="utf-8")
    cols = ["scenario", "county_classified_no_uplift_counties",
            "county_classified_no_uplift_population", "county_classified_general_no_uplift_counties",
            "grid_uplift_population", "grid_no_uplift_population", "spearman_uplift_vs_main",
            "spearman_A_crit_vs_main", "uplift_flip_counties", "general_flip_counties"]
    print(summary_df[cols].to_string(index=False), flush=True)
    print("PASS: aggregation, endpoints and monotonicity", flush=True)


if __name__ == "__main__":
    main_run()
