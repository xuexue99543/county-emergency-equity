# -*- coding: utf-8 -*-
"""Build the v12 construction-weight gradient from frozen v7 CSVs only.

The main, down-weighted, confirmed-only and L0-only v7 files are four views of
one ordered occurrence table.  Cross-checking all four reconstructs build
status, tier and occurrence-specific L0 without a database or key-valued
replacement of duplicate hospital/coordinate occurrences.
"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get("RESTRICTED_DATA_ROOT", PROJECT / "restricted_data"))
R = RESTRICTED_ROOT / "results"
RAW_KS = RESTRICTED_ROOT / "raw/key_specialty/key_specialty_all_v10.csv"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
FULL_L1 = {"national": 1.4, "provincial": 1.2}
DOWN_L1 = {"national": 1.1, "provincial": 1.0}
KEY = ["hospital_name", "lng", "lat"]
EPS = 1e-15


def lambda_tag(value):
    return f"{value:.2f}".replace(".", "p")


def read_supply(name):
    d = pd.read_csv(R / name, encoding="utf-8-sig")
    assert list(d.columns) == ["hospital_name", "lng", "lat", "w", "S"]
    assert d[["hospital_name", "lng", "lat", "w", "S"]].notna().all().all()
    assert (d["S"] == 1).all()
    return d


def keys(frame):
    return list(map(tuple, frame[KEY].itertuples(index=False, name=None)))


def reconstruct_specialty(sp):
    """Return one row per main occurrence with fully cross-checked components."""
    main = read_supply(f"supply_v7_{sp}.csv")
    down = read_supply(f"supply_v7_{sp}_downw.csv")
    confirmed = read_supply(f"supply_v7_{sp}_confonly.csv")
    l0 = read_supply(f"supply_v7_{sp}_l0only.csv")
    assert main[KEY].equals(down[KEY]), f"{sp}: main/downw occurrence order differs"
    assert len(main) == len(down)

    # A reduced main weight uniquely identifies a build-only L1 record in v7.
    is_build = main["w"].to_numpy() > down["w"].to_numpy() + 1e-12
    tier = np.full(len(main), "", dtype=object)
    status = np.full(len(main), "general_only", dtype=object)
    l1_rows = main["w"].to_numpy() > 0.8 + 1e-12
    status[is_build] = "build"
    status[l1_rows & ~is_build] = "confirmed"
    tier[l1_rows & np.isclose(main["w"], 1.4, rtol=0, atol=1e-12)] = "national"
    tier[l1_rows & np.isclose(main["w"], 1.2, rtol=0, atol=1e-12)] = "provincial"
    assert np.all(~l1_rows | (tier != "")), f"{sp}: unrecognized L1 main weight"
    assert np.all(~is_build | l1_rows), f"{sp}: build record without full L1 weight"
    assert set(main["w"].round(12)) <= {0.3, 0.5, 0.8, 1.2, 1.4}

    # L0-only is an order-preserving filtered view.  General-only rows are
    # compulsory matches.  For L1 rows, reject ambiguous duplicate keys rather
    # than guessing which occurrence carries L0.
    main_keys, l0_keys = keys(main), keys(l0)
    main_key_series = pd.Series(main_keys)
    l0_counts = pd.Series(l0_keys).value_counts()
    for key, idx in main_key_series.groupby(main_key_series, sort=False).groups.items():
        idx = list(idx)
        n_l1 = int(l1_rows[idx].sum())
        compulsory = int((~l1_rows[idx]).sum())
        unknown = int(l0_counts.get(key, 0)) - compulsory
        if n_l1 > 1 and 0 < unknown < n_l1:
            raise AssertionError(f"{sp}: ambiguous duplicate L0 occurrence key {key}")

    general = np.zeros(len(main), dtype=float)
    j = 0
    for i, key in enumerate(main_keys):
        if not l1_rows[i]:
            assert j < len(l0) and key == l0_keys[j], f"{sp}: compulsory L0 row mismatch at {i}"
            general[i] = float(l0.iloc[j]["w"])
            assert abs(general[i] - float(main.iloc[i]["w"])) <= 1e-12
            j += 1
        elif j < len(l0) and key == l0_keys[j]:
            general[i] = float(l0.iloc[j]["w"])
            j += 1
    assert j == len(l0), f"{sp}: unconsumed L0 occurrences"
    assert np.all(general <= main["w"].to_numpy() + 1e-12)
    assert set(np.round(general, 12)) <= {0.0, 0.3, 0.5, 0.8}

    # Independently validate the confirmed-only view and all down-weighted
    # values.  This also checks that duplicate occurrences were not overwritten.
    expected_down = main["w"].to_numpy().copy()
    for i in np.flatnonzero(is_build):
        expected_down[i] = max(general[i], DOWN_L1[tier[i]])
    np.testing.assert_allclose(down["w"], expected_down, rtol=0, atol=1e-12)

    confirmed_expected = main.loc[~is_build].copy()
    build_with_l0 = main.iloc[np.flatnonzero(is_build & (general > 0))].copy()
    build_with_l0["w"] = general[is_build & (general > 0)]
    # Confirmed-only retains original order across the two subsets, so validate
    # by a second ordered walk rather than concatenating/sorting occurrences.
    conf_keys = keys(confirmed)
    j = 0
    for i, key in enumerate(main_keys):
        if (not is_build[i]) or general[i] > 0:
            assert j < len(confirmed) and key == conf_keys[j], f"{sp}: confonly occurrence mismatch at {i}"
            expected = general[i] if is_build[i] else float(main.iloc[i]["w"])
            assert abs(float(confirmed.iloc[j]["w"]) - expected) <= 1e-12
            j += 1
    assert j == len(confirmed), f"{sp}: unconsumed confonly occurrences"
    assert len(confirmed) == len(confirmed_expected) + len(build_with_l0)

    out = main.copy()
    out.insert(0, "occurrence_id", np.arange(len(main), dtype=int))
    out.insert(0, "specialty", sp)
    out = out.rename(columns={"w": "w_main"})
    out["w_general"] = general
    out["ks_status"] = status
    out["ks_tier"] = tier
    out["w_downw_reconstructed"] = expected_down
    out["l1_full_weight"] = np.where(l1_rows, main["w"], 0.0)
    return out


def scenario_weights(occ, lam):
    """max(L0, lambda*L1) only for build; all other occurrences stay fixed."""
    assert 0 <= lam <= 1
    w = occ["w_main"].to_numpy(float).copy()
    build = occ["ks_status"].to_numpy() == "build"
    general = occ["w_general"].to_numpy(float)
    full = occ["l1_full_weight"].to_numpy(float)
    w[build] = np.maximum(general[build], lam * full[build])
    return w


def source_audit():
    ks = pd.read_csv(RAW_KS, encoding="utf-8-sig", dtype=str).fillna("")
    eligible = ks[ks["tier"].isin(FULL_L1) & ks["in_scope"].isin(SPS) &
                  (ks["not_counted_flag"] != "True")].copy()
    eligible["status"] = np.where(
        eligible["is_build_project"].str.lower().eq("true"), "build", "confirmed")
    rows = []
    for sp in SPS:
        for status in ["build", "confirmed"]:
            for tier in ["national", "provincial"]:
                g = eligible[(eligible["in_scope"] == sp) &
                             (eligible["status"] == status) & (eligible["tier"] == tier)]
                rows.append({"specialty": sp, "status": status, "tier": tier,
                             "eligible_source_records": len(g)})
    out = pd.DataFrame(rows)
    totals = out.groupby("status")["eligible_source_records"].sum().to_dict()
    assert len(eligible) == 1358 and totals == {"build": 456, "confirmed": 902}
    return out


def main():
    source = source_audit()
    source.to_csv(R / "construction_source_records_v12.csv", index=False, encoding="utf-8-sig")
    occurrences = []
    construction_rows = []
    weight_rows = []
    for sp in SPS:
        occ = reconstruct_specialty(sp)
        occurrences.append(occ)
        duplicate_keys = int(occ.duplicated(KEY).sum())
        counts = occ.groupby(["ks_status", "ks_tier"], dropna=False).size().to_dict()
        construction_rows.append({
            "specialty": sp, "main_occurrences": len(occ),
            "general_positive_occurrences": int((occ["w_general"] > 0).sum()),
            "build_occurrences": int((occ["ks_status"] == "build").sum()),
            "confirmed_occurrences": int((occ["ks_status"] == "confirmed").sum()),
            "general_only_occurrences": int((occ["ks_status"] == "general_only").sum()),
            "build_national_occurrences": int(((occ["ks_status"] == "build") & (occ["ks_tier"] == "national")).sum()),
            "build_provincial_occurrences": int(((occ["ks_status"] == "build") & (occ["ks_tier"] == "provincial")).sum()),
            "build_only_zero_L0_occurrences": int(((occ["ks_status"] == "build") & (occ["w_general"] == 0)).sum()),
            "duplicate_occurrences_beyond_first": duplicate_keys,
            "unique_hospital_coordinate_keys": occ[KEY].drop_duplicates().shape[0],
            "status_tier_counts": json.dumps({str(k): int(v) for k, v in counts.items()}, ensure_ascii=False),
        })
        # Preserve the frozen coordinate tokens verbatim.  Numeric CSV
        # round-trips can move a latitude by one ulp and break exact endpoints.
        source_text = pd.read_csv(R / f"supply_v7_{sp}.csv", encoding="utf-8-sig",
                                  dtype=str, keep_default_na=False)
        assert source_text["hospital_name"].equals(occ["hospital_name"])
        base = source_text[["hospital_name", "lng", "lat", "S"]].copy()
        paired_general = base.copy()
        paired_general["w"] = occ["w_general"].to_numpy()
        paired_general = paired_general[["hospital_name", "lng", "lat", "w", "S"]]
        paired_general.to_csv(R / f"supply_v12_{sp}_general_paired.csv", index=False, encoding="utf-8-sig")
        previous = None
        for lam in LAMBDAS:
            w = scenario_weights(occ, lam)
            assert np.all(w >= occ["w_general"].to_numpy() - EPS)
            assert np.isfinite(w).all() and (w >= 0).all()
            if previous is not None:
                assert np.all(w >= previous), f"{sp}: supply weights decreased at lambda={lam}"
            previous = w.copy()
            out = base.copy()
            out["w"] = w
            out = out[["hospital_name", "lng", "lat", "w", "S"]]
            tag = lambda_tag(lam)
            out.to_csv(R / f"supply_v12_{sp}_lambda_{tag}.csv", index=False, encoding="utf-8-sig")
            unchanged = occ["ks_status"] != "build"
            np.testing.assert_array_equal(w[unchanged], occ.loc[unchanged, "w_main"])
            weight_rows.append({
                "specialty": sp, "lambda": lam, "occurrences": len(out),
                "positive_weight_occurrences": int((w > 0).sum()),
                "zero_weight_occurrences": int((w == 0).sum()),
                "general_weight_sum": occ["w_general"].sum(),
                "combined_weight_sum": w.sum(),
                "build_weight_sum": w[occ["ks_status"] == "build"].sum(),
                "confirmed_weight_sum": w[occ["ks_status"] == "confirmed"].sum(),
                "general_only_weight_sum": w[occ["ks_status"] == "general_only"].sum(),
                "build_weight_increase_vs_lambda0": w[occ["ks_status"] == "build"].sum() - occ.loc[occ["ks_status"] == "build", "w_general"].sum(),
                "min_combined_minus_general": np.min(w - occ["w_general"].to_numpy()),
                "rows_and_coordinates_match_main": bool(out[KEY].equals(source_text[KEY])),
            })
        expected_lambda0 = occ["w_main"].to_numpy().copy()
        build_mask = occ["ks_status"].to_numpy() == "build"
        expected_lambda0[build_mask] = occ.loc[build_mask, "w_general"]
        np.testing.assert_array_equal(scenario_weights(occ, 0), expected_lambda0)
        np.testing.assert_array_equal(scenario_weights(occ, 1), occ["w_main"])
        print(sp, construction_rows[-1], flush=True)

    pd.DataFrame(construction_rows).to_csv(R / "supply_construction_v12.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weight_rows).to_csv(R / "supply_weight_audit_v12.csv", index=False, encoding="utf-8-sig")
    pd.concat(occurrences, ignore_index=True).to_csv(R / "supply_occurrence_audit_v12.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    weights = pd.DataFrame(weight_rows)
    invariant = weights.groupby("specialty")[["general_weight_sum", "confirmed_weight_sum", "general_only_weight_sum"]].nunique()
    assert (invariant == 1).all().all()
    manifest = {
        "source": "frozen v7 main/downw/confonly/l0only CSVs; raw key_specialty_all_v10 only for source-record counts",
        "lambda_values": LAMBDAS, "full_L1_weights": FULL_L1,
        "rule": "build=max(L0, lambda*full L1); confirmed and general-only unchanged; all main occurrences retained",
        "paired_general": "separate general_paired supply contains occurrence-specific L0 for every main row; lambda=0 is confirmed-only plus build L0",
        "source_eligible_records": 1358, "source_build_records": 456, "source_confirmed_records": 902,
        "database_access": False, "online_data_access": False,
        "v11_files_modified": False,
    }
    (R / "supply_construction_v12.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS: v12 supply construction and conservation", flush=True)


if __name__ == "__main__":
    main()
