# -*- coding: utf-8 -*-
"""Build v11 paired/sensitivity supplies from frozen v7 CSVs; no database access.

Scenarios
- evidencemiss_l0: exactly the v7 evidence-missing combined rows/coordinates;
  original L0 and appended rows receive L0 weights, while certification-only
  placeholders receive zero weight. Thus both sides have identical hospitals.
- l1equal: national/provincial L1 weights both set to 1.3 (midpoint of 1.4/1.2).
- alt_l0: L0 tertiary/secondary/primary weights 1.0/0.6/0.4; the combined side
  applies the same alternative L0 weights while retaining L1 1.4/1.2.
- nested: combined main restricted to hospitals with positive specialty L0 weight.
- poionly_l0: L0 restricted to the hospitals in the high-precision combined set.
"""
from pathlib import Path
from collections import defaultdict, deque
import os
import json
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get("RESTRICTED_DATA_ROOT", PROJECT / "restricted_data"))
R = RESTRICTED_ROOT / "results"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
KEY = ["hospital_name", "lng", "lat"]
ALT_L0 = {0.8: 1.0, 0.5: 0.6, 0.3: 0.4}


def read(name):
    return pd.read_csv(R / name, encoding="utf-8-sig")


def write(df, name, allow_zero=False):
    assert set(["hospital_name", "lng", "lat", "w", "S"]).issubset(df.columns)
    assert df[["lng", "lat", "w"]].notna().all().all()
    assert (df["w"] >= 0).all() if allow_zero else (df["w"] > 0).all()
    df.to_csv(R / name, index=False, encoding="utf-8-sig")
    return int(len(df))


def alt_weight(s):
    out = s.copy()
    for old, new in ALT_L0.items():
        out.loc[np.isclose(s, old, rtol=0, atol=1e-12)] = new
    return out


def paired_l0_weights(main_df, l0, ev):
    """Match original L0 rows by key and source occurrence, exactly once each."""
    l0_weight = defaultdict(deque)
    for row in l0.itertuples(index=False):
        key = tuple(getattr(row, col) for col in KEY)
        l0_weight[key].append(float(row.w))
    weights = []
    for i, row in enumerate(ev.itertuples(index=False)):
        key = tuple(getattr(row, col) for col in KEY)
        if i >= len(main_df):
            weights.append(float(row.w))
        elif l0_weight[key]:
            weights.append(l0_weight[key].popleft())
        else:
            weights.append(0.0)
    assert all(not q for q in l0_weight.values()), "Unconsumed original L0 occurrence"
    expected = float(l0["w"].sum() + ev.iloc[len(main_df):]["w"].sum())
    assert abs(float(np.sum(weights)) - expected) <= 1e-9, "L0 weight conservation failed"
    assert np.all(np.asarray(weights) <= ev["w"].to_numpy(float)), "combined < L0 row weight"
    return np.asarray(weights, dtype=float)


def main():
    counts = []
    appended = {}
    for sp in SPS:
        main_df = read(f"supply_v7_{sp}.csv")
        l0 = read(f"supply_v7_{sp}_l0only.csv")
        ev = read(f"supply_v7_{sp}_evidencemiss.csv")
        poi = read(f"supply_v7_{sp}_poionly.csv")
        # v7 construction concatenated the complete main table before additions.
        pd.testing.assert_frame_equal(
            ev.iloc[:len(main_df)][list(main_df.columns)].reset_index(drop=True),
            main_df.reset_index(drop=True), check_dtype=False)
        new = ev.iloc[len(main_df):].copy()
        assert len(ev) == len(main_df) + len(new)
        assert new["w"].isin([0.5, 0.8]).all(), "Appended rows must use L0 grade priors"
        appended[sp] = new

        # Retain zero-weight certification-only placeholders so both sides have
        # exactly the same rows/coordinates. Zero-weight rows cannot contribute
        # accessibility in the engine (C_j = S_j*w_j/D_j = 0).
        ev_l0 = ev.copy()
        ev_l0["w"] = paired_l0_weights(main_df, l0, ev)
        assert len(ev_l0) == len(ev)
        assert ev_l0[KEY].equals(ev[KEY])
        write(ev_l0, f"supply_v11_{sp}_evidencemiss_l0.csv", allow_zero=True)

        l1eq = main_df.copy()
        l1eq.loc[l1eq["w"] > 0.8 + 1e-12, "w"] = 1.3
        write(l1eq, f"supply_v11_{sp}_l1equal.csv")

        l0_alt = l0.copy()
        l0_alt["w"] = alt_weight(l0_alt["w"])
        assert np.isfinite(l0_alt["w"]).all()
        write(l0_alt, f"supply_v11_{sp}_alt_l0.csv")
        combined_alt = main_df.copy()
        base_mask = combined_alt["w"] <= 0.8 + 1e-12
        combined_alt.loc[base_mask, "w"] = alt_weight(combined_alt.loc[base_mask, "w"])
        write(combined_alt, f"supply_v11_{sp}_alt_combined.csv")

        l0_keys = set(map(tuple, l0[KEY].itertuples(index=False, name=None)))
        nested = main_df[main_df[KEY].apply(tuple, axis=1).isin(l0_keys)].copy()
        write(nested, f"supply_v11_{sp}_nested.csv")
        assert set(map(tuple, nested[KEY].itertuples(index=False, name=None))) == l0_keys

        poi_keys = set(map(tuple, poi[KEY].itertuples(index=False, name=None)))
        poi_l0 = l0[l0[KEY].apply(tuple, axis=1).isin(poi_keys)].copy()
        write(poi_l0, f"supply_v11_{sp}_poionly_l0.csv")

        counts.append({
            "specialty": sp,
            "main_hospital_specialty_rows": len(main_df),
            "l0_hospital_specialty_rows": len(l0),
            "certification_only_hospital_specialty_rows": len(main_df) - len(nested),
            "evidence_missing_appended_hospital_specialty_rows": len(new),
            "appended_tertiary_rows": int(np.isclose(new["w"], 0.8).sum()),
            "appended_secondary_rows": int(np.isclose(new["w"], 0.5).sum()),
            "evidencemiss_l0_rows": len(ev_l0),
            "nested_rows": len(nested),
            "l1equal_changed_rows": int((l1eq["w"] != main_df["w"]).sum()),
            "alt_l0_rows": len(l0_alt),
            "poionly_l0_rows": len(poi_l0),
        })
        print(sp, counts[-1], flush=True)
    counts_df = pd.DataFrame(counts)
    counts_df.to_csv(R / "supply_construction_v11.csv", index=False, encoding="utf-8-sig")
    # Appended rows are retained separately only for aggregate auditing; these are
    # restricted hospital-level files and are never copied to the public candidate.
    all_new = pd.concat([d.assign(specialty=sp) for sp, d in appended.items()], ignore_index=True)
    all_new.to_csv(R / "evidencemiss_appended_v11.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "source": "frozen v7 supply CSVs",
        "paired_evidence_rule": "combined=v7 evidencemiss; L0=v7 specialty L0 + appended rows",
        "l1_equal_weight": 1.3,
        "alternative_l0_weights": ALT_L0,
        "specialties": counts,
        "unique_appended_hospital_coordinate_keys": int(all_new[KEY].drop_duplicates().shape[0]),
    }
    (R / "supply_construction_v11.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS: v11 supply construction", flush=True)


if __name__ == "__main__":
    main()
