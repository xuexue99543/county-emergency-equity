# -*- coding: utf-8 -*-
"""Aggregate all v11 scenarios and compute B1/B2 and required sensitivities."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from s5_v11_analysis_lib import (PROJECT, R, RESTRICTED_ROOT, SPS, EPS, GridAggregator,
    inequality_rows, scenario_summary, geographic_summaries, specialty_coverage_rows,
    weighted_quantile)


def files(prefix, suffix):
    return {sp: f"grid_acc_{prefix}_{sp}_{suffix}.csv" for sp in SPS}


def definitions():
    return {
        "main": (files("v7", "d60"), files("v7", "l0only")),
        "evidencemiss_paired": (files("v7", "evidencemiss"), files("v11", "evidencemiss_l0")),
        "l1equal_1p3": (files("v11", "l1equal"), files("v7", "l0only")),
        "alternative_l0_1p0_0p6_0p4": (files("v11", "alt_combined"), files("v11", "alt_l0")),
        "nested_reweighting": (files("v11", "nested"), files("v7", "l0only")),
        "radius48km": (files("v7", "d48"), files("v11", "l0_d48")),
        "radius72km": (files("v7", "d72"), files("v11", "l0_d72")),
        "high_precision_paired": (files("v7", "poionly"), files("v11", "poionly_l0")),
    }


def typology_rows(df, scenario):
    rows = []
    for level, col in [("national", None), ("region", "region"), ("province", "province")]:
        groups = [("National", df)] if col is None else list(df.groupby(col))
        for name, g in groups:
            for typ, h in g.groupby("typology"):
                rows.append({"scenario": scenario, "level": level, "geography": name,
                             "typology": typ, "counties": len(h), "population": h["pop"].sum(),
                             "population_share": h["pop"].sum() / g["pop"].sum(),
                             "estimand": "county-classified population, not resident grid coverage"})
    return rows


def coverage_distribution(df):
    rows = []
    metrics = ["grid_share_general", "grid_share_combined", "grid_share_uplift"] + [f"cover_{s}" for s in SPS]
    for metric in metrics:
        for weighting in ["unweighted_counties", "population_weighted"]:
            for q in [0, .1, .25, .5, .75, .9, 1]:
                value = (df[metric].quantile(q) if weighting == "unweighted_counties"
                         else weighted_quantile(df[metric], df["pop"], q))
                rows.append({"metric": metric, "weighting": weighting, "quantile": q,
                             "within_county_population_share": value})
        rows.append({"metric": metric, "weighting": "unweighted_counties", "quantile": "mean",
                     "within_county_population_share": df[metric].mean()})
    return rows


def external_validation(main, poi):
    rows = []

    def add(module, label, x, y, subset):
        d = pd.DataFrame({"x": x, "y": y}).dropna()
        if subset == "double_positive":
            d = d[(d["x"] > EPS) & (d["y"] > EPS)]
        elif subset == "stroke_positive":
            d = d[d["y"] > EPS]
        test = stats.spearmanr(d["x"], d["y"])
        n = len(d)
        threshold_x = d["x"].quantile(.2)
        threshold_y = d["y"].quantile(.2)
        low_x = d["x"] <= threshold_x
        low_y = d["y"] <= threshold_y
        denom = min(int(low_x.sum()), int(low_y.sum()))
        rows.append({
            "module": module, "estimand": subset, "n": n,
            "spearman_rho": test.statistic, "p_value": test.pvalue,
            "zero_x": int((d["x"] <= EPS).sum()), "zero_y": int((d["y"] <= EPS).sum()),
            "unique_x": int(d["x"].nunique()), "unique_y": int(d["y"].nunique()),
            "tie_method": "scipy.stats.spearmanr average ranks; zero ties retained",
            "lowest_quintile_rule": "<= empirical 0.2 quantile (includes all boundary ties)",
            "lowest_quintile_n_x": int(low_x.sum()), "lowest_quintile_n_y": int(low_y.sum()),
            "lowest_quintile_intersection_n": int((low_x & low_y).sum()),
            "lowest_quintile_overlap_min_denom": (int((low_x & low_y).sum()) / denom if denom else np.nan),
        })

    for label, df in [("main", main), ("high_precision", poi)]:
        add(f"combined_vs_stroke_{label}", label, df["A_crit"], main["A_stroke"], "all_eligible")
        add(f"combined_vs_stroke_{label}", label, df["A_crit"], main["A_stroke"], "double_positive")
    neuro = (main["A_neurology"] + main["A_neurosurgery"]) / 2
    add("neuro_vs_stroke", "main", neuro, main["A_stroke"], "all_eligible")
    add("neuro_vs_stroke", "main", neuro, main["A_stroke"], "stroke_positive")
    add("combined_vs_tertiary", "main", main["A_crit"], main["A_tert"], "all_eligible")
    return pd.DataFrame(rows)


def qianxian(main):
    qx = pd.read_csv(RESTRICTED_ROOT / "raw/qianxian/qianxian_hospitals.csv",
                     encoding="utf-8-sig", dtype=str)
    fix = {"祁阳县": "祁阳市", "子长县": "子长市", "偃师市": "偃师区", "沙湾县": "沙湾市",
           "双江拉祜族佤族布朗族傣族自治县人": "双江拉祜族佤族布朗族傣族自治县"}
    name2code = {}
    for _, r in main.iterrows():
        name2code.setdefault(r["name"], r["county_code"])
    raw_names = set(qx["county"].dropna().unique())
    fixed_names = {fix.get(c, c) for c in raw_names}
    codes = {name2code[c] for c in fixed_names if c in name2code}
    unmatched = sorted(c for c in fixed_names if c not in name2code)
    d = main.copy()
    d["is_qx"] = d["county_code"].isin(codes)
    gap = d["typology"] == "general_covered_critical_beyond"
    a = int((d["is_qx"] & gap).sum()); b = int((d["is_qx"] & ~gap).sum())
    c = int((~d["is_qx"] & gap).sum()); e = int((~d["is_qx"] & ~gap).sum())
    odds, p = stats.fisher_exact([[a, b], [c, e]], alternative="two-sided")
    se = np.sqrt(1/a + 1/b + 1/c + 1/e)
    z = stats.norm.ppf(.975)
    out = pd.DataFrame([{
        "name_fix_count": len(fix), "name_fixes": json.dumps(fix, ensure_ascii=False),
        "qianxian_raw_unique_names": len(raw_names), "matched_county_codes": len(codes),
        "unmatched_names_after_fix_count": len(unmatched),
        "qianxian_gap_a": a, "qianxian_other_b": b,
        "other_gap_c": c, "other_other_d": e,
        "odds_ratio": odds, "fisher_exact_two_sided_p": p,
        "ci95_method": "Woolf log-odds normal approximation",
        "or_ci95_low": np.exp(np.log(odds) - z * se),
        "or_ci95_high": np.exp(np.log(odds) + z * se),
        "interpretation": "exploratory unadjusted known-groups association; not causal or confirmatory",
    }])
    return out


def main_run():
    b2_only = os.environ.get("V11_B2_ONLY") == "1"
    cached = {}
    if b2_only:
        for key, filename in {
            "summary": "scenario_summary_v11.csv",
            "geo": "scenario_geographic_v11.csv",
            "typo": "county_typology_v11.csv",
            "ineq": "inequality_v11.csv",
            "migration": "typology_migration_v11.csv",
        }.items():
            cached[key] = pd.read_csv(R / filename, encoding="utf-8-sig")
    agg = None if b2_only else GridAggregator()
    scenarios = {}
    summaries = []
    geo = []
    typo = []
    ineq = []
    for tag, (combined, l0) in definitions().items():
        county_file = "county_capability_v11.csv" if tag == "main" else f"county_{tag}_v11.csv"
        if b2_only and tag != "evidencemiss_paired":
            print(f"REUSE {tag}: {county_file}", flush=True)
            df = pd.read_csv(R / county_file, encoding="utf-8-sig", dtype={"county_code": str})
        else:
            if agg is None:
                agg = GridAggregator()
            missing = [f for f in list(combined.values()) + list(l0.values()) if not (R / f).exists()]
            if missing:
                raise FileNotFoundError(f"Missing required grids for {tag}: {missing}")
            print(f"AGGREGATE {tag}", flush=True)
            df = agg.aggregate(combined, l0)
            # Preserve external comparators verbatim from frozen v7 county table.
            old = pd.read_csv(R / "county_capability_v7.csv", encoding="utf-8-sig",
                              dtype={"county_code": str}).set_index("county_code")
            df["A_stroke"] = df["county_code"].map(old["A_stroke"])
            df["A_tert"] = df["county_code"].map(old["A_tert"])
            if tag == "evidencemiss_paired":
                assert df["critical_uplift"].min() >= -EPS, "Substantive negative paired uplift"
            df.to_csv(R / county_file, index=False, encoding="utf-8-sig")
        assert len(df) == 2848 and df["county_code"].is_unique
        assert np.allclose(df["critical_uplift"], df["A_crit"] - df["A_general"], atol=1e-20)
        scenarios[tag] = df
        if b2_only and tag != "evidencemiss_paired":
            summaries.append(cached["summary"].loc[cached["summary"]["scenario"] == tag].iloc[0].to_dict())
            for key, target in (("geo", geo), ("typo", typo), ("ineq", ineq)):
                cached_rows = cached[key].loc[cached[key]["scenario"] == tag]
                target.extend(cached_rows.to_dict("records"))
            continue
        summaries.append(scenario_summary(df, tag, scenarios.get("main")))
        geo.extend(geographic_summaries(df, tag))
        typo.extend(typology_rows(df, tag))
        ineq.extend(inequality_rows(df, tag))
    main_df = scenarios["main"]
    if not b2_only:
        main_df.to_csv(R / "county_capability_v11.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(R / "scenario_summary_v11.csv", index=False, encoding="utf-8-sig")
    geo_df = pd.DataFrame(geo)
    geo_df.to_csv(R / "scenario_geographic_v11.csv", index=False, encoding="utf-8-sig")
    if not b2_only:
        geo_df[(geo_df["scenario"] == "main") & (geo_df["level"] == "region")].to_csv(
            R / "Table4_region_v11.csv", index=False, encoding="utf-8-sig")
        geo_df[(geo_df["scenario"] == "main") & (geo_df["level"] == "province")].to_csv(
            R / "Table7_provincial_v11.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(typo).to_csv(R / "county_typology_v11.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ineq).to_csv(R / "inequality_v11.csv", index=False, encoding="utf-8-sig")
    if not b2_only:
        specialty_coverage_rows_df = pd.DataFrame(specialty_coverage_rows(main_df, "main"))
        specialty_coverage_rows_df.to_csv(R / "grid_specialty_coverage_v11.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(coverage_distribution(main_df)).to_csv(
            R / "within_county_coverage_distribution_v11.csv", index=False, encoding="utf-8-sig")

    # Main versus scenario county-type migration.
    migrations = []
    for tag, df in scenarios.items():
        if tag == "main":
            continue
        if b2_only and tag != "evidencemiss_paired":
            migrations.append(cached["migration"].loc[cached["migration"]["scenario"] == tag].copy())
            continue
        ct = pd.crosstab(main_df["typology"], df["typology"])
        ct.index.name = "main_typology"; ct.columns.name = "scenario_typology"
        migrations.append(ct.reset_index().melt(id_vars="main_typology", var_name="scenario_typology",
                                                value_name="counties").assign(scenario=tag))
    pd.concat(migrations, ignore_index=True).to_csv(R / "typology_migration_v11.csv", index=False, encoding="utf-8-sig")

    # Nested scenario quantifies the contribution of certification-only entrants.
    if not b2_only:
        construction = pd.read_csv(R / "supply_construction_v11.csv", encoding="utf-8-sig").set_index("specialty")
        nested = scenarios["nested_reweighting"]
        contributions = []
        for sp in SPS:
            delta = main_df[f"A_{sp}"] - nested[f"A_{sp}"]
            contributions.append({"specialty": sp,
                "certification_only_hospital_specialty_rows": int(construction.loc[sp, "certification_only_hospital_specialty_rows"]),
                "counties_with_positive_combined_reduction_when_excluded": int((delta > EPS).sum()),
                "population_in_affected_counties": main_df.loc[delta > EPS, "pop"].sum(),
                "population_weighted_A_reduction": np.average(delta, weights=main_df["pop"])})
        pd.DataFrame(contributions).to_csv(R / "certification_only_contribution_v11.csv", index=False, encoding="utf-8-sig")

    # Four-incomplete-roster-province exclusion sensitivity.
    excluded = main_df["province"].astype(str).str.contains("浙江|河北|四川|广东")
    excluded_names = sorted(main_df.loc[excluded, "province"].unique())
    if b2_only:
        excl_summary = pd.read_csv(R / "exclude_four_provinces_v11.csv", encoding="utf-8-sig").iloc[0].to_dict()
    else:
        keep = main_df.loc[~excluded].copy()
        excl_summary = scenario_summary(keep, "exclude_Zhejiang_Hebei_Sichuan_Guangdong", main_df.loc[~excluded])
        pd.DataFrame([excl_summary]).to_csv(R / "exclude_four_provinces_v11.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(inequality_rows(keep, "exclude_four_provinces")).to_csv(
            R / "exclude_four_provinces_inequality_v11.csv", index=False, encoding="utf-8-sig")

    if b2_only:
        qx = pd.read_csv(R / "qianxian_validation_v11.csv", encoding="utf-8-sig")
    else:
        ext = external_validation(main_df, scenarios["high_precision_paired"])
        ext.to_csv(R / "external_validation_v11.csv", index=False, encoding="utf-8-sig")
        qx = qianxian(main_df)
        qx.to_csv(R / "qianxian_validation_v11.csv", index=False, encoding="utf-8-sig")
        manifest = {"eps": EPS, "counties": len(main_df), "mapped_grids": agg.n_grids,
                    "scenarios": list(scenarios), "excluded_province_labels": excluded_names,
                    "county_typology_estimand": "county-classified population",
                    "grid_estimands": "resident population on grid cells above EPS",
                    "old_unpaired_evidence_rho_0p46_and_flip_26p8": "withdrawn; not generated or reused"}
        (R / "analysis_manifest_v11.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    headline = {"main": summaries[0], "evidencemiss_paired": summaries[1],
                "radius48km": next(x for x in summaries if x["scenario"] == "radius48km"),
                "radius72km": next(x for x in summaries if x["scenario"] == "radius72km"),
                "high_precision_paired": next(x for x in summaries if x["scenario"] == "high_precision_paired"),
                "exclude_four_provinces": excl_summary,
                "qianxian": qx.drop(columns=["name_fixes"]).iloc[0].to_dict()}
    (R / "repair_headline_v11.json").write_text(json.dumps(headline, ensure_ascii=False, indent=2,
        default=lambda o: o.item() if isinstance(o, np.generic) else str(o)), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(qx.to_string(index=False), flush=True)
    print("PASS: v11 aggregation and analyses", flush=True)


if __name__ == "__main__":
    main_run()
