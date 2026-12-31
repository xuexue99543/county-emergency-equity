# -*- coding: utf-8 -*-
"""Aggregate evidence-missing additions by specialty/geography without the DB.

County/province assignment is inferred from the nearest county-mapped 1-km grid,
because credentialed access to the original hospital profile was unavailable.
This is a disclosed spatial crosswalk, not a claim about source-field completeness.
"""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from s5_v11_analysis_lib import PROJECT, R, RESTRICTED_ROOT, SPS, POP_FILE

KEY = ["hospital_name", "lng", "lat"]


def xyz(lon, lat):
    lo = np.radians(np.asarray(lon, float)); la = np.radians(np.asarray(lat, float))
    return np.column_stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])


def main():
    county = pd.read_csv(R / "county_capability_v11.csv", encoding="utf-8-sig",
                         dtype={"county_code": str})
    cmap = pd.read_csv(R / "grid_county_map.csv", dtype={"county_code": "string"})
    cmap["county_code"] = cmap["county_code"].str.replace(r"\.0$", "", regex=True)
    valid = cmap["county_code"].notna()
    cmap = cmap.loc[valid].copy()
    grid = pd.read_csv(POP_FILE, usecols=["lon", "lat"])
    idx = cmap["grid_idx"].to_numpy(dtype=np.int64)
    tree = cKDTree(xyz(grid.iloc[idx]["lon"], grid.iloc[idx]["lat"]))
    del grid

    additions = pd.read_csv(R / "evidencemiss_appended_v11.csv", encoding="utf-8-sig")
    points = additions[KEY].drop_duplicates().reset_index(drop=True)
    _, nearest = tree.query(xyz(points["lng"], points["lat"]), k=1)
    points["county_code"] = cmap.iloc[nearest]["county_code"].to_numpy()
    points = points.merge(county[["county_code", "province", "region"]], on="county_code", how="left")
    assert points["province"].notna().all()
    assigned = additions.merge(points, on=KEY, how="left", validate="many_to_one")
    assigned["grade"] = np.where(np.isclose(assigned["w"], .8), "tertiary", "secondary")
    grouped = assigned.groupby(["specialty", "region", "province", "grade"], dropna=False).agg(
        appended_hospital_specialty_rows=("hospital_name", "size"),
        unique_appended_hospital_coordinate_keys=("hospital_name", "size")).reset_index()
    # Each row is unique within specialty by construction; report both raw rows and keys.
    grouped["unique_appended_hospital_coordinate_keys"] = grouped.apply(
        lambda r: assigned[(assigned["specialty"] == r["specialty"]) &
                           (assigned["region"] == r["region"]) &
                           (assigned["province"] == r["province"]) &
                           (assigned["grade"] == r["grade"])][KEY].drop_duplicates().shape[0], axis=1)
    grouped["geocoding_crosswalk"] = "nearest county-mapped 1-km grid"
    grouped.to_csv(R / "evidencemiss_additions_geography_v11.csv", index=False, encoding="utf-8-sig")

    overall = assigned[KEY + ["w", "province", "region"]].drop_duplicates()
    overall["grade"] = np.where(np.isclose(overall["w"], .8), "tertiary", "secondary")
    overall.groupby(["region", "province", "grade"]).size().rename(
        "unique_appended_hospitals").reset_index().to_csv(
        R / "evidencemiss_unique_hospitals_geography_v11.csv", index=False, encoding="utf-8-sig")

    # Certification-only rows by specialty/geography, using the same disclosed crosswalk.
    cert_rows = []
    for sp in SPS:
        m = pd.read_csv(R / f"supply_v7_{sp}.csv", encoding="utf-8-sig")
        n = pd.read_csv(R / f"supply_v7_{sp}_l0only.csv", encoding="utf-8-sig")
        nested_keys = set(map(tuple, n[KEY].itertuples(index=False, name=None)))
        d = m[~m[KEY].apply(tuple, axis=1).isin(nested_keys)].copy()
        d["specialty"] = sp
        cert_rows.append(d)
    cert = pd.concat(cert_rows, ignore_index=True)
    cert_points = cert[KEY].drop_duplicates().reset_index(drop=True)
    _, nearest = tree.query(xyz(cert_points["lng"], cert_points["lat"]), k=1)
    cert_points["county_code"] = cmap.iloc[nearest]["county_code"].to_numpy()
    cert_points = cert_points.merge(county[["county_code", "province", "region"]], on="county_code", how="left")
    cert = cert.merge(cert_points, on=KEY, how="left", validate="many_to_one")
    cert.groupby(["specialty", "region", "province"]).size().rename(
        "certification_only_hospital_specialty_rows").reset_index().to_csv(
        R / "certification_only_geography_v11.csv", index=False, encoding="utf-8-sig")

    lineage = pd.DataFrame([
        {"input": "WorldPop grid", "rows": int(valid.size), "mapped_rows": int(valid.sum())},
        {"input": "grid_county_map.csv", "rows": len(valid), "mapped_rows": int(valid.sum())},
        {"input": "county_capability_v11.csv", "rows": len(county), "mapped_rows": county["county_code"].nunique()},
        {"input": "evidencemiss_appended_v11.csv", "rows": len(additions),
         "mapped_rows": len(assigned)},
    ])
    lineage.to_csv(R / "input_lineage_v11.csv", index=False, encoding="utf-8-sig")
    flow = pd.DataFrame([
        {"item": "analysis_county_units", "value": len(county), "status": "recomputed_from_v11_county_table"},
        {"item": "mapped_population_grids", "value": int(valid.sum()), "status": "recomputed_from_grid_county_map"},
        {"item": "source_boundary_units_2853", "value": 2853, "status": "reported_v10_not_independently_recomputed"},
        {"item": "five_excluded_counties_identities_and_missing_fields", "value": "", "status": "pending_restricted_boundary_input"},
        {"item": "hospital_roster_50599_to_final_5325_mutually_exclusive_flow", "value": "", "status": "pending_restricted_profile_input"},
        {"item": "department_field_missing_denominators_by_province_grade", "value": "", "status": "pending_restricted_profile_input"},
        {"item": "geocoded_evidence_missing_appended_hospital_specialty_rows", "value": len(additions),
         "status": "recomputed_from_v7_supply_tables_not_total_missing_department_fields"},
    ])
    flow.to_csv(R / "flow_evidence_status_v11.csv", index=False, encoding="utf-8-sig")
    summary = {"unique_appended_hospital_coordinate_keys": len(points),
               "appended_hospital_specialty_rows": len(additions),
               "unique_certification_only_hospital_coordinate_keys": len(cert_points),
               "certification_only_hospital_specialty_rows": len(cert),
               "geographic_assignment": "nearest county-mapped 1-km grid; inferred, not source county field"}
    (R / "spatial_audit_summary_v11.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS: spatial audit; assignments are nearest-grid inference", flush=True)


if __name__ == "__main__":
    main()
