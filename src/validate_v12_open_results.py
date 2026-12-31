"""Database-independent arithmetic and cross-table checks for public v12 tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EPS = 1e-15
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
TYPES = ["dual_covered", "general_covered_critical_beyond", "critical_only", "dual_beyond"]


def tag(lam):
    return f"{lam:.2f}".replace(".", "p")


def close(a, b, tol=1e-8):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)


def gini(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    order = np.argsort(x, kind="mergesort")
    x, w = x[order], w[order]
    cw = np.insert(np.cumsum(w) / w.sum(), 0, 0.0)
    cx = np.insert(np.cumsum(x * w) / np.sum(x * w), 0, 0.0)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(max(0.0, 1 - 2 * integrate(cx, cw)))


def theil(df, col):
    x, w = df[col].to_numpy(float), df["pop"].to_numpy(float)
    mu = np.average(x, weights=w)
    p = w / w.sum()
    ratio = x / mu
    total = float(np.sum(p * ratio * np.log(np.where(x > 0, ratio, 1e-12))))
    between = 0.0
    for _, d in df.groupby("region"):
        wg, xg = d["pop"].to_numpy(float), d[col].to_numpy(float)
        mug = np.average(xg, weights=wg)
        between += (wg.sum() / w.sum()) * (mug / mu) * np.log(max(mug / mu, 1e-12))
    return total, float(between)


def weighted_quantile(values, weights, q):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values, kind="mergesort")
    v, w = values[order], weights[order]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def expected_coverage(df, lam):
    rows = []
    groups = [("national", "National", df)]
    groups += [("region", key, g) for key, g in df.groupby("region", dropna=False)]
    groups += [("province", key, g) for key, g in df.groupby("province", dropna=False)]
    groups += [("county", key, g) for key, g in df.groupby("county_code", dropna=False)]
    for level, geography, g in groups:
        for sp in SPS:
            pop = g["pop"].sum()
            covered = g[f"grid_pop_cover_{sp}"].sum()
            general = g[f"grid_pop_general_cover_{sp}"].sum()
            rows.append({"scenario": f"lambda_{tag(lam)}", "lambda": lam,
                         "level": level, "geography": str(geography), "specialty": sp,
                         "population": pop, "covered_population": covered,
                         "covered_share": covered / pop,
                         "general_covered_population": general,
                         "general_covered_share": general / pop})
    return rows


def main():
    counties = {}
    reference = None
    previous = None
    for lam in LAMBDAS:
        d = pd.read_csv(RES / f"county_capability_v12_lambda_{tag(lam)}.csv",
                        encoding="utf-8-sig", dtype={"county_code": str})
        assert len(d) == 2848 and d["county_code"].notna().all() and d["county_code"].is_unique
        assert d["scenario"].eq(f"lambda_{tag(lam)}").all()
        assert (d["lambda"] == lam).all()
        close(d["critical_uplift"].sub(d["A_crit"] - d["A_general"]).abs().max(), 0, 1e-18)
        assert d["critical_uplift"].min() >= -EPS
        general = d["A_general"] > EPS
        uplift = d["critical_uplift"] > EPS
        expected_type = np.select([general & uplift, general & ~uplift, ~general & uplift],
                                  ["dual_covered", "general_covered_critical_beyond", "critical_only"],
                                  default="dual_beyond")
        assert np.array_equal(d["typology"], expected_type)
        for metric in ["general", "combined", "uplift", "any_specialty"]:
            assert d[f"grid_pop_{metric}"].between(-1e-6, d["pop"] + 1e-6).all()
            close((d[f"grid_share_{metric}"] * d["pop"] - d[f"grid_pop_{metric}"]).abs().max(), 0, 1e-6)
        close((d["cover_general"] - d["grid_share_general"]).abs().max(), 0, 1e-15)
        close((d["cover_crit"] - d["grid_share_combined"]).abs().max(), 0, 1e-15)
        close((d["cover_any_sp"] - d["grid_share_any_specialty"]).abs().max(), 0, 1e-15)
        close(d["grid_pop_no_uplift"].sum(), d["pop"].sum() - d["grid_pop_uplift"].sum())
        if reference is None:
            reference = d
        else:
            assert d["county_code"].equals(reference["county_code"])
            np.testing.assert_array_equal(d["A_general"], reference["A_general"])
            assert np.all(d["A_crit"].to_numpy() >= previous["A_crit"].to_numpy() - EPS)
        previous = d
        counties[lam] = d
    main_df = counties[1.0]

    summary = pd.read_csv(RES / "scenario_summary_v12.csv", encoding="utf-8-sig")
    assert summary["lambda"].tolist() == LAMBDAS and len(summary) == 5
    for _, row in summary.iterrows():
        lam = float(row["lambda"])
        d = counties[lam]
        gap = d["critical_uplift"] <= EPS
        direct = gap & (d["A_general"] > EPS)
        assert int(row.counties) == 2848
        close(row.population, d["pop"].sum())
        assert int(row.county_classified_no_uplift_counties) == int(gap.sum())
        close(row.county_classified_no_uplift_population, d.loc[gap, "pop"].sum())
        assert int(row.county_classified_general_no_uplift_counties) == int(direct.sum())
        close(row.county_classified_general_no_uplift_population, d.loc[direct, "pop"].sum())
        for name, col in [("grid_no_uplift_population", "grid_pop_no_uplift"),
                          ("grid_general_covered_population", "grid_pop_general"),
                          ("grid_combined_covered_population", "grid_pop_combined"),
                          ("grid_uplift_population", "grid_pop_uplift")]:
            close(getattr(row, name), d[col].sum())
            close(getattr(row, name.replace("population", "share")), d[col].sum() / d["pop"].sum())
        close(row.spearman_uplift_vs_main,
              stats.spearmanr(d["critical_uplift"], main_df["critical_uplift"]).statistic)
        close(row.spearman_A_crit_vs_main,
              stats.spearmanr(d["A_crit"], main_df["A_crit"]).statistic)
        flips = (d["critical_uplift"] > EPS) != (main_df["critical_uplift"] > EPS)
        general_flips = (d["A_general"] > EPS) != (main_df["A_general"] > EPS)
        assert int(row.uplift_flip_counties) == int(flips.sum())
        close(row.uplift_flip_rate, flips.mean())
        assert int(row.uplift_loss_vs_main_counties) == int(((main_df["critical_uplift"] > EPS) & (d["critical_uplift"] <= EPS)).sum())
        assert int(row.uplift_gain_vs_main_counties) == int(((main_df["critical_uplift"] <= EPS) & (d["critical_uplift"] > EPS)).sum())
        assert int(row.general_flip_counties) == int(general_flips.sum())
    up = summary["grid_uplift_population"].to_numpy()
    no = summary["grid_no_uplift_population"].to_numpy()
    assert np.all(np.diff(up) >= 0) and np.all(np.diff(no) <= 0)
    np.testing.assert_allclose(summary["county_classified_no_uplift_population"],
        [540232157.49, 464439711.88, 426892923.22, 236514047.85, 236514047.85], rtol=0, atol=.01)
    np.testing.assert_allclose(no, [695410458.15, 639060559.35, 602611374.75, 436872720.40, 436872046.65], rtol=0, atol=.01)
    assert summary["uplift_flip_counties"].tolist() == [608, 457, 394, 0, 0]
    close(no[3] - no[4], 673.75, 1e-8)

    # The lambda=1 public table remains the v11 main; v11 B2 remains unchanged.
    v11 = pd.read_csv(RES / "county_capability_v11.csv", encoding="utf-8-sig", dtype={"county_code": str})
    for col in ["A_general", "A_crit", "critical_uplift"] + [f"A_{sp}" for sp in SPS]:
        assert np.allclose(main_df[col], v11[col], rtol=1e-12, atol=1e-18), col
    v11s = pd.read_csv(RES / "scenario_summary_v11.csv", encoding="utf-8-sig").set_index("scenario")
    close(v11s.loc["evidencemiss_paired", "uplift_flip_rate"], 0)
    close(v11s.loc["evidencemiss_paired", "spearman_uplift_vs_main"], 0.9980397595872235, 1e-14)

    # Aggregated supply/source audits expose counts and weights, never hospital rows.
    source = pd.read_csv(RES / "construction_source_records_v12.csv", encoding="utf-8-sig")
    assert source.groupby("status")["eligible_source_records"].sum().to_dict() == {"build": 456, "confirmed": 902}
    occ = pd.read_csv(RES / "supply_construction_v12.csv", encoding="utf-8-sig")
    assert int(occ["main_occurrences"].sum()) == 15587
    assert int(occ["general_positive_occurrences"].sum()) == 15425
    assert int(occ["build_occurrences"].sum()) == 405 and int(occ["confirmed_occurrences"].sum()) == 865
    assert int(occ["general_only_occurrences"].sum()) == 14317
    weights = pd.read_csv(RES / "supply_weight_audit_v12.csv", encoding="utf-8-sig")
    assert len(weights) == 30 and weights["rows_and_coordinates_match_main"].all()
    for _, g in weights.groupby("specialty"):
        g = g.sort_values("lambda")
        assert g["lambda"].tolist() == LAMBDAS
        for col in ["general_weight_sum", "confirmed_weight_sum", "general_only_weight_sum"]:
            assert g[col].nunique() == 1
        assert np.all(np.diff(g["combined_weight_sum"]) >= 0)
        assert g["min_combined_minus_general"].min() >= -EPS
    np.testing.assert_allclose(weights.groupby("lambda")["combined_weight_sum"].sum(),
                               [10243.6, 10264.95, 10291.9, 10362.8, 10487.2], rtol=0, atol=1e-9)

    # Independent weighted Gini/Theil calculations for every scenario and measure.
    inequality = pd.read_csv(RES / "inequality_v12.csv", encoding="utf-8-sig")
    assert len(inequality) == 45
    for _, row in inequality.iterrows():
        lam = float(row["lambda"])
        d = counties[lam]
        total, between = theil(d, row.measure)
        close(row.gini, gini(d[row.measure], d["pop"]), 1e-12)
        close(row.theil, total, 1e-12)
        close(row.between_region, between, 1e-12)
        close(row.within_region, total - between, 1e-12)
        close(row.between_share, between / total, 1e-12)

    # National/region/province aggregates and four-type/migration tables.
    geo = pd.read_csv(RES / "scenario_geographic_v12.csv", encoding="utf-8-sig")
    typ = pd.read_csv(RES / "county_typology_v12.csv", encoding="utf-8-sig")
    migration = pd.read_csv(RES / "typology_migration_v12.csv", encoding="utf-8-sig")
    assert len(geo) == 195 and len(typ) == 780 and len(migration) == 80
    for lam in LAMBDAS:
        d = counties[lam]
        for level, col in [("national", None), ("region", "region"), ("province", "province")]:
            groups = [("National", d)] if col is None else list(d.groupby(col, dropna=False))
            part = geo[(geo["lambda"] == lam) & (geo["level"] == level)].set_index("geography")
            assert len(part) == len(groups)
            for name, g in groups:
                row = part.loc[name]
                assert int(row["counties"]) == len(g)
                close(row["population"], g["pop"].sum())
                close(row["county_classified_no_uplift_population"], g.loc[g["critical_uplift"] <= EPS, "pop"].sum())
                for metric in ["general", "combined", "uplift", "any_specialty"]:
                    close(row[f"grid_pop_{metric}"], g[f"grid_pop_{metric}"].sum())
        national_typ = typ[(typ["lambda"] == lam) & (typ["level"] == "national")].set_index("typology")
        assert int(national_typ["counties"].sum()) == 2848
        for kind in TYPES:
            h = d[d["typology"] == kind]
            assert int(national_typ.loc[kind, "counties"]) == len(h)
            close(national_typ.loc[kind, "population"], h["pop"].sum())
        ct = pd.crosstab(main_df["typology"], d["typology"]).reindex(index=TYPES, columns=TYPES, fill_value=0)
        published = migration[migration["lambda"] == lam].set_index(["main_typology", "scenario_typology"])
        for before in TYPES:
            for after in TYPES:
                assert int(published.loc[(before, after), "counties"]) == int(ct.loc[before, after])

    # Six-specialty means, minima, and all geographic grid-resident coverage rows.
    specialty = pd.read_csv(RES / "specialty_scenario_summary_v12.csv", encoding="utf-8-sig")
    assert len(specialty) == 30
    for _, row in specialty.iterrows():
        lam = float(row["lambda"])
        d, sp = counties[lam], row.specialty
        close(row.population_weighted_A_combined, np.average(d[f"A_{sp}"], weights=d["pop"]))
        close(row.population_weighted_A_general, np.average(d[f"L0_{sp}"], weights=d["pop"]))
        close(row.population_weighted_A_uplift, np.average(d[f"A_{sp}"] - d[f"L0_{sp}"], weights=d["pop"]))
        assert int(row.combined_positive_counties) == int((d[f"A_{sp}"] > EPS).sum())
        assert int(row.general_positive_counties) == int((d[f"L0_{sp}"] > EPS).sum())
        close(row.combined_covered_population, d[f"grid_pop_cover_{sp}"].sum())
        close(row.general_covered_population, d[f"grid_pop_general_cover_{sp}"].sum())
        close(row.min_county_A_combined_minus_general, (d[f"A_{sp}"] - d[f"L0_{sp}"]).min(), 1e-18)
    published_coverage = pd.read_csv(RES / "grid_specialty_coverage_v12.csv", encoding="utf-8-sig",
                                     dtype={"geography": str})
    expected = pd.DataFrame([r for lam in LAMBDAS for r in expected_coverage(counties[lam], lam)])
    keys = ["scenario", "lambda", "level", "geography", "specialty"]
    assert len(published_coverage) == len(expected) == 86610
    compared = expected.merge(published_coverage, on=keys, suffixes=("_e", "_p"), validate="one_to_one")
    assert len(compared) == len(expected)
    for col in ["population", "covered_population", "covered_share", "general_covered_population", "general_covered_share"]:
        tolerance = 1e-6 if "population" in col else 1e-12
        close(np.max(np.abs(compared[f"{col}_e"] - compared[f"{col}_p"])), 0, tolerance)

    # Quantiles use only county-level coverage summaries, not individual grid rows.
    distribution = pd.read_csv(RES / "within_county_coverage_distribution_v12.csv", encoding="utf-8-sig")
    assert len(distribution) == 675
    for _, row in distribution.iterrows():
        lam = float(row["lambda"])
        d = counties[lam]
        if row.weighting == "population_weighted":
            value = weighted_quantile(d[row.metric], d["pop"], float(row["quantile"]))
        elif str(row["quantile"]) == "mean":
            value = d[row.metric].mean()
        else:
            value = d[row.metric].quantile(float(row["quantile"]))
        close(row.within_county_population_share, value, 1e-12)

    grid_audit = pd.read_csv(RES / "grid_audit_v12.csv", encoding="utf-8-sig")
    assert len(grid_audit) == 6 and grid_audit["endpoint_pass"].all()
    assert (grid_audit["lambda0_vs_v7_confonly_not_close_cells"] == 0).all()
    assert (grid_audit["lambda1_vs_v7_main_not_close_cells"] == 0).all()
    assert (grid_audit["substantive_monotonic_violations"] == 0).all()
    endpoint = json.loads((RES / "endpoint_validation_v12.json").read_text(encoding="utf-8"))
    assert endpoint["grid_endpoint_pass"] and endpoint["grid_substantive_monotonic_violations"] == 0
    assert endpoint["tolerance"] == {"grid_rtol": 1e-12, "grid_atol": 1e-18, "substantive_EPS": EPS}
    manifest = json.loads((RES / "analysis_manifest_v12.json").read_text(encoding="utf-8"))
    assert manifest["lambda_values"] == LAMBDAS and manifest["counties"] == 2848 and manifest["eps"] == EPS
    headline = json.loads((RES / "repair_headline_v12.json").read_text(encoding="utf-8"))
    assert len(headline["scenarios"]) == 5 and headline["endpoint_validation"] == endpoint

    result = {
        "status": "PASS",
        "scope": "derived public table arithmetic and cross-table consistency; not a rerun of restricted spatial inputs",
        "lambda_values": LAMBDAS,
        "raw_counties_per_lambda": 2848,
        "county_classified_no_uplift_population": summary["county_classified_no_uplift_population"].tolist(),
        "grid_no_uplift_population": no.tolist(),
        "lambda_0p75_minus_lambda_1_grid_no_uplift_population": float(no[3] - no[4]),
        "spearman_uplift_vs_main": summary["spearman_uplift_vs_main"].tolist(),
        "spearman_A_crit_vs_main_note": "combined-score rank stability only; not uplift robustness",
        "uplift_flip_counties": summary["uplift_flip_counties"].astype(int).tolist(),
        "source_records": {"build": 456, "confirmed": 902},
        "main_occurrences": {"build": 405, "confirmed": 865, "L0_positive": 15425},
        "grid_endpoint_pass": True,
        "v11_B2_unchanged": True,
        "public_grid_rows_released": 0,
        "public_hospital_rows_released": 0,
    }
    out = RES / "open_validation_summary_v12.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"PASS: v12 open-data checks; saved {out}")


if __name__ == "__main__":
    main()
