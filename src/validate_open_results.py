"""Database-independent arithmetic and cross-table checks for public v11 tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EPS = 1e-15


def close(a, b, tol=1e-7):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)


def gini(x, w):
    order = np.argsort(x, kind="mergesort")
    x, w = np.asarray(x)[order], np.asarray(w)[order]
    cw = np.insert(np.cumsum(w) / np.sum(w), 0, 0.0)
    cx = np.insert(np.cumsum(x * w) / np.sum(x * w), 0, 0.0)
    return float(max(0.0, 1 - 2 * np.trapezoid(cx, cw)))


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


def main():
    # Raw-row and key checks precede any filtering.
    raw = pd.read_csv(RES / "county_capability_v11.csv", encoding="utf-8-sig",
                      dtype={"county_code": str})
    assert len(raw) == 2848, len(raw)
    assert raw["county_code"].notna().all() and raw["county_code"].is_unique
    df = raw[raw["province"].notna() & raw["typology"].notna()].copy()
    assert len(df) == len(raw), "Filtering unexpectedly changed the analysis set"
    for col in ["pop", "A_general", "A_crit", "critical_uplift"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    close(np.max(np.abs(df["critical_uplift"] - (df["A_crit"] - df["A_general"]))), 0, 1e-18)
    gap = df["critical_uplift"] <= EPS
    general = df["A_general"] > EPS
    direct = gap & general
    assert int(gap.sum()) == 781 and int(direct.sum()) == 625
    close(df.loc[gap, "pop"].sum(), 236514047.85)
    close(df.loc[direct, "pop"].sum(), 221414558.53)
    expected_type = np.select(
        [general & ~gap, general & gap, ~general & ~gap],
        ["dual_covered", "general_covered_critical_beyond", "critical_only"],
        default="dual_beyond")
    assert (df["typology"].to_numpy() == expected_type).all()
    assert (df["pop"] > 0).all()
    for col in ["cover_general", "cover_crit", "cover_any_sp"]:
        assert df[col].between(0, 1).all(), col
    close((df["cover_general"] - df["grid_share_general"]).abs().max(), 0, 1e-15)
    close((df["cover_crit"] - df["grid_share_combined"]).abs().max(), 0, 1e-15)
    close((df["cover_any_sp"] - df["grid_share_any_specialty"]).abs().max(), 0, 1e-15)
    for metric in ["general", "combined", "uplift", "any_specialty"]:
        assert (df[f"grid_pop_{metric}"] >= -1e-6).all()
        assert (df[f"grid_pop_{metric}"] <= df["pop"] + 1e-6).all()
        close(df[f"grid_pop_{metric}"].sum(), (df[f"grid_share_{metric}"] * df["pop"]).sum(), 1e-8)

    # Four-type county and population sums.
    typ = df.groupby("typology").agg(counties=("county_code", "size"), population=("pop", "sum"))
    assert int(typ["counties"].sum()) == 2848
    close(typ["population"].sum(), df["pop"].sum())
    public_typ = pd.read_csv(RES / "county_typology_v11.csv", encoding="utf-8-sig")
    public_typ = public_typ[(public_typ["scenario"] == "main") & (public_typ["level"] == "national")]
    assert int(public_typ["counties"].sum()) == 2848
    close(public_typ["population"].sum(), df["pop"].sum())
    assert set(public_typ["typology"]) == set(typ.index)

    # Regional/provincial tables must add back to the national population and grid totals.
    geo = pd.read_csv(RES / "scenario_geographic_v11.csv", encoding="utf-8-sig")
    main_geo = geo[geo["scenario"] == "main"]
    national = main_geo[main_geo["level"] == "national"].iloc[0]
    for level in ["region", "province"]:
        part = main_geo[main_geo["level"] == level]
        close(part["population"].sum(), df["pop"].sum())
        assert int(part["counties"].sum()) == 2848
        for metric in ["grid_pop_general", "grid_pop_combined", "grid_pop_uplift"]:
            close(part[metric].sum(), df[metric].sum())
        published_name = "Table4_region_v11.csv" if level == "region" else "Table7_provincial_v11.csv"
        published = pd.read_csv(RES / published_name, encoding="utf-8-sig")
        assert len(published) == len(part)
        compare = part.merge(published, on=["scenario", "level", "geography"], suffixes=("_a", "_b"))
        assert len(compare) == len(part)
        close((compare["population_a"] - compare["population_b"]).abs().max(), 0, 1e-8)
    close(national["population"], df["pop"].sum())

    # Specialty coverage at all geographic levels must be internally consistent.
    sp = pd.read_csv(RES / "grid_specialty_coverage_v11.csv", encoding="utf-8-sig")
    assert set(sp["level"]) == {"national", "region", "province", "county"}
    assert len(sp[sp["level"] == "county"]) == 2848 * 6
    for level in ["region", "province", "county"]:
        part = sp[sp["level"] == level].groupby("specialty")["covered_population"].sum()
        nat = sp[sp["level"] == "national"].set_index("specialty")["covered_population"]
        close((part.sort_index() - nat.sort_index()).abs().max(), 0, 1e-6)

    # Scenario summary and paired evidence-missing values must match their county files.
    summary = pd.read_csv(RES / "scenario_summary_v11.csv", encoding="utf-8-sig").set_index("scenario")
    assert "evidencemiss_paired" in summary.index
    for tag in summary.index:
        filename = "county_capability_v11.csv" if tag == "main" else f"county_{tag}_v11.csv"
        d = pd.read_csv(RES / filename, encoding="utf-8-sig", dtype={"county_code": str})
        assert len(d) == 2848 and d["county_code"].is_unique
        row = summary.loc[tag]
        close(row["population"], d["pop"].sum())
        close(row["grid_uplift_population"], d["grid_pop_uplift"].sum())
        close(row["grid_no_uplift_population"], d["pop"].sum() - d["grid_pop_uplift"].sum())

    paired = pd.read_csv(RES / "county_evidencemiss_paired_v11.csv", encoding="utf-8-sig",
                         dtype={"county_code": str})
    assert paired["critical_uplift"].min() >= -EPS, "Substantive negative paired uplift"
    assert (paired["county_code"].to_numpy() == df["county_code"].to_numpy()).all()
    flips = ((paired["critical_uplift"] > EPS) != (df["critical_uplift"] > EPS))
    close(summary.loc["evidencemiss_paired", "uplift_flip_rate"], flips.mean())
    close(summary.loc["evidencemiss_paired", "spearman_uplift_vs_main"],
          stats.spearmanr(paired["critical_uplift"], df["critical_uplift"]).statistic)

    migrations = pd.read_csv(RES / "typology_migration_v11.csv", encoding="utf-8-sig")
    expected_migration = pd.crosstab(df["typology"], paired["typology"])
    published_migration = migrations[migrations["scenario"] == "evidencemiss_paired"]
    assert int(published_migration["counties"].sum()) == 2848
    for (main_type, paired_type), n in expected_migration.stack().items():
        match = published_migration[(published_migration["main_typology"] == main_type) &
                                    (published_migration["scenario_typology"] == paired_type)]
        assert len(match) == 1 and int(match.iloc[0]["counties"]) == int(n)

    inequality = pd.read_csv(RES / "inequality_v11.csv", encoding="utf-8-sig")
    paired_inequality = inequality[inequality["scenario"] == "evidencemiss_paired"].set_index("measure")
    for measure, row in paired_inequality.iterrows():
        total, between = theil(paired, measure)
        close(row["gini"], gini(paired[measure].to_numpy(float), paired["pop"].to_numpy(float)))
        close(row["theil"], total)
        close(row["between_region"], between)
        close(row["between_share"], between / total)

    # One Thousand-County result: counts, OR, exact Fisher p, and CI all agree.
    qx = pd.read_csv(RES / "qianxian_validation_v11.csv", encoding="utf-8-sig").iloc[0]
    a, b = int(qx["qianxian_gap_a"]), int(qx["qianxian_other_b"])
    c, e = int(qx["other_gap_c"]), int(qx["other_other_d"])
    assert a + b + c + e == 2848 and int(qx["name_fix_count"]) == 5
    odds, p = stats.fisher_exact([[a, b], [c, e]], alternative="two-sided")
    close(qx["odds_ratio"], odds)
    close(qx["fisher_exact_two_sided_p"], p)
    se = np.sqrt(1/a + 1/b + 1/c + 1/e)
    z = stats.norm.ppf(.975)
    close(qx["or_ci95_low"], np.exp(np.log(odds) - z*se))
    close(qx["or_ci95_high"], np.exp(np.log(odds) + z*se))

    result = {
        "status": "PASS", "scope": "derived public table arithmetic and cross-table consistency; not a rerun of restricted spatial inputs",
        "raw_counties": len(raw), "unique_county_codes": int(raw["county_code"].nunique()),
        "population_million": df["pop"].sum()/1e6,
        "county_classified_no_uplift": {"counties": int(gap.sum()),
            "population_million": df.loc[gap, "pop"].sum()/1e6},
        "grid_resident_no_uplift_population_million": (df["pop"].sum()-df["grid_pop_uplift"].sum())/1e6,
        "grid_resident_general_covered_population_million": df["grid_pop_general"].sum()/1e6,
        "grid_resident_combined_covered_population_million": df["grid_pop_combined"].sum()/1e6,
        "grid_resident_uplift_population_million": df["grid_pop_uplift"].sum()/1e6,
        "paired_evidencemissing_flip_rate": float(summary.loc["evidencemiss_paired", "uplift_flip_rate"]),
        "paired_evidencemissing_flip_counties": int(flips.sum()),
        "paired_evidencemissing_min_county_uplift": float(paired["critical_uplift"].min()),
        "paired_evidencemissing_spearman_uplift_vs_main": float(summary.loc["evidencemiss_paired", "spearman_uplift_vs_main"]),
        "paired_evidencemissing_uplift_gini": float(paired_inequality.loc["critical_uplift", "gini"]),
        "paired_evidencemissing_uplift_theil": float(paired_inequality.loc["critical_uplift", "theil"]),
        "qianxian": {"table": [[a, b], [c, e]], "odds_ratio": odds,
                     "fisher_exact_two_sided_p": p,
                     "ci95": [float(qx["or_ci95_low"]), float(qx["or_ci95_high"])]},
    }
    out = RES / "open_validation_summary_v11.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"PASS: v11 open-data checks; saved {out}")


if __name__ == "__main__":
    main()
