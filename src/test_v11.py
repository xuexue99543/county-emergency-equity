# -*- coding: utf-8 -*-
"""Deterministic unit and input-contract tests for the v11 repair."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "core"))
from s5_v11_analysis_lib import SPS, EPS, gini, classify, theil_decomp
from s5_v11_prepare_supplies import paired_l0_weights

PUBLIC_RESULTS = HERE.parent / "results"


class V11Tests(unittest.TestCase):
    def test_gini_simple(self):
        self.assertAlmostEqual(gini([0, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(gini([2, 2], [1, 3]), 0.0)

    def test_gini_signed_input(self):
        with self.assertRaises(ValueError):
            gini([-2 * EPS, 1], [1, 1])
        self.assertAlmostEqual(gini([-EPS / 2, 1], [1, 1]), 0.5)

    def test_theil_signed_input(self):
        d = pd.DataFrame({"x": [-2 * EPS, 1], "pop": [1, 1], "region": ["r", "r"]})
        with self.assertRaises(ValueError):
            theil_decomp(d, "x")
        d.loc[0, "x"] = -EPS / 2
        total, between = theil_decomp(d, "x")
        self.assertAlmostEqual(total, np.log(2))
        self.assertAlmostEqual(between, 0.0)

    def test_duplicate_key_occurrence_conservation(self):
        # Synthetic facilities only: open tests never require hospital-level inputs.
        main = pd.DataFrame({"hospital_name": ["Facility A", "Facility A"],
                             "lng": [100.0, 100.0], "lat": [30.0, 30.0],
                             "w": [1.12, 1.12]})
        l0 = main.copy()
        l0["w"] = [0.5, 0.8]
        ev = pd.concat([main, pd.DataFrame({"hospital_name": ["Facility B"],
            "lng": [101.0], "lat": [31.0], "w": [0.5]})], ignore_index=True)
        weights = paired_l0_weights(main, l0, ev)
        np.testing.assert_array_equal(weights, [0.5, 0.8, 0.5])
        self.assertAlmostEqual(weights.sum(), l0["w"].sum() + 0.5, delta=1e-9)
        self.assertTrue((weights <= ev["w"]).all())
        with self.assertRaisesRegex(AssertionError, "Unconsumed"):
            paired_l0_weights(main, pd.concat([l0, l0.iloc[[0]]], ignore_index=True), ev)

    def test_eps_classification(self):
        d = pd.DataFrame({"A_general": [EPS, EPS*2, 0, 1],
                          "critical_uplift": [EPS, EPS*2, 1, 0]})
        self.assertEqual(classify(d).tolist(), ["dual_beyond", "dual_covered",
                                                "critical_only", "general_covered_critical_beyond"])

    def test_paired_evidence_rows_and_coordinates_synthetic(self):
        for _ in SPS:
            main = pd.DataFrame({"hospital_name": ["Facility A", "Facility B"],
                                 "lng": [100.0, 101.0], "lat": [30.0, 31.0],
                                 "w": [1.12, 1.12]})
            original = main.iloc[[0]].copy()
            original["w"] = [0.8]
            combined = pd.concat([main, pd.DataFrame({"hospital_name": ["Facility C"],
                "lng": [102.0], "lat": [32.0], "w": [0.5]})], ignore_index=True)
            weights = paired_l0_weights(main, original, combined)
            np.testing.assert_array_equal(weights, [0.8, 0.0, 0.5])
            self.assertEqual(len(combined), len(weights))
            self.assertTrue((weights >= 0).all())
            self.assertTrue((combined["w"] >= weights).all())
            expected = original["w"].sum() + combined.iloc[len(main):]["w"].sum()
            self.assertAlmostEqual(weights.sum(), expected, delta=1e-9)
            paired = combined.copy()
            paired["w"] = weights
            pd.testing.assert_frame_equal(paired[["hospital_name", "lng", "lat"]],
                                          combined[["hospital_name", "lng", "lat"]])

    def test_paired_county_uplift_domain(self):
        d = pd.read_csv(PUBLIC_RESULTS / "county_evidencemiss_paired_v11.csv",
                        encoding="utf-8-sig", dtype={"county_code": str})
        self.assertEqual(len(d), 2848)
        self.assertGreaterEqual(d["critical_uplift"].min(), -EPS)

    def test_public_county_contract(self):
        f = PUBLIC_RESULTS / "county_capability_v11.csv"
        d = pd.read_csv(f, encoding="utf-8-sig", dtype={"county_code": str})
        self.assertEqual(len(d), 2848)
        self.assertTrue(d["county_code"].is_unique)
        self.assertLess(np.max(np.abs(d["critical_uplift"] - d["A_crit"] + d["A_general"])), 1e-18)
        for c in ["cover_general", "cover_crit", "cover_any_sp"]:
            self.assertTrue(d[c].between(0, 1).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
