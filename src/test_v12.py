# -*- coding: utf-8 -*-
"""No-skip synthetic and public-table tests for the v12 lambda gradient."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))
from s5_v12_prepare_supplies import SPS, LAMBDAS, lambda_tag, scenario_weights
from s5_v12_analysis_lib import EPS, gini, theil_decomp, classify

PUBLIC_RESULTS = HERE.parent / "results"


class V12Tests(unittest.TestCase):
    @staticmethod
    def synthetic():
        return pd.DataFrame({
            "w_main": [1.4, 1.2, 1.4, 0.5, 1.2, 1.2],
            "w_general": [0.8, 0.8, 0.0, 0.5, 0.0, 0.0],
            "l1_full_weight": [1.4, 1.2, 1.4, 0.0, 1.2, 1.2],
            "ks_status": ["build", "build", "build", "general_only", "confirmed", "confirmed"],
        })

    def test_lambda_endpoints(self):
        d = self.synthetic()
        np.testing.assert_array_equal(scenario_weights(d, 0), [0.8, 0.8, 0.0, 0.5, 1.2, 1.2])
        np.testing.assert_array_equal(scenario_weights(d, 1), d["w_main"])
        for bad in [np.nextafter(0.0, -1.0), np.nextafter(1.0, 2.0)]:
            with self.assertRaises(AssertionError):
                scenario_weights(d, bad)

    def test_max_threshold_and_nextafter(self):
        d = self.synthetic().iloc[[0]].copy()
        threshold = 0.8 / 1.4
        below = np.nextafter(threshold, 0.0)
        above = np.nextafter(threshold, 1.0)
        self.assertEqual(scenario_weights(d, below)[0], 0.8)
        self.assertGreater(scenario_weights(d, above)[0], 0.8)
        expected = {0.25: [0.8], 0.5: [0.8], 0.75: [1.05], 1.0: [1.4]}
        for lam, value in expected.items():
            np.testing.assert_allclose(scenario_weights(d, lam), value, rtol=0, atol=1e-15)

    def test_confirmed_general_only_and_zero_build_rows(self):
        d = pd.concat([self.synthetic(), self.synthetic()], ignore_index=True)
        fixed = d["ks_status"] != "build"
        previous = np.zeros(len(d))
        for lam in LAMBDAS:
            w = scenario_weights(d, lam)
            self.assertEqual(len(w), 12)  # zero-weight build occurrences are retained
            np.testing.assert_array_equal(w[fixed], d.loc[fixed, "w_main"])
            self.assertTrue(np.all(w >= previous))
            self.assertTrue(np.all(w >= d["w_general"]))
            previous = w

    def test_source_and_occurrence_audit_counts(self):
        source = pd.read_csv(PUBLIC_RESULTS / "construction_source_records_v12.csv", encoding="utf-8-sig")
        self.assertEqual(source.groupby("status")["eligible_source_records"].sum().to_dict(),
                         {"build": 456, "confirmed": 902})
        self.assertEqual(int(source["eligible_source_records"].sum()), 1358)
        occ = pd.read_csv(PUBLIC_RESULTS / "supply_construction_v12.csv", encoding="utf-8-sig")
        self.assertEqual(int(occ["main_occurrences"].sum()), 15587)
        self.assertEqual(int(occ["general_positive_occurrences"].sum()), 15425)
        self.assertEqual(int(occ["build_occurrences"].sum()), 405)
        self.assertEqual(int(occ["confirmed_occurrences"].sum()), 865)
        self.assertEqual(int(occ["general_only_occurrences"].sum()), 14317)
        self.assertEqual(int(occ["duplicate_occurrences_beyond_first"].sum()), 125)
        self.assertEqual(int(occ["build_only_zero_L0_occurrences"].sum()), 69)

    def test_public_weight_conservation_and_monotonicity(self):
        w = pd.read_csv(PUBLIC_RESULTS / "supply_weight_audit_v12.csv", encoding="utf-8-sig")
        self.assertEqual(len(w), 30)
        for _, group in w.groupby("specialty"):
            group = group.sort_values("lambda")
            self.assertEqual(group["lambda"].tolist(), LAMBDAS)
            for col in ["general_weight_sum", "confirmed_weight_sum", "general_only_weight_sum"]:
                self.assertEqual(group[col].nunique(), 1)
            self.assertTrue(np.all(np.diff(group["combined_weight_sum"]) >= 0))
            self.assertTrue((group["min_combined_minus_general"] >= -EPS).all())
            self.assertTrue(group["rows_and_coordinates_match_main"].all())
        totals = w.groupby("lambda")["combined_weight_sum"].sum()
        np.testing.assert_allclose(totals.to_numpy(), [10243.6, 10264.95, 10291.9, 10362.8, 10487.2], atol=1e-9, rtol=0)

    def test_gini_lorenz_origin_and_signed_input(self):
        self.assertAlmostEqual(gini([0, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(gini([2, 2], [1, 3]), 0.0)
        with self.assertRaises(ValueError):
            gini([-2 * EPS, 1], [1, 1])
        self.assertAlmostEqual(gini([-EPS / 2, 1], [1, 1]), 0.5)

    def test_theil_signed_input_and_other_region(self):
        d = pd.DataFrame({"x": [-2 * EPS, 1], "pop": [1, 1], "region": ["Other", "Other"]})
        with self.assertRaises(ValueError):
            theil_decomp(d, "x")
        d.loc[0, "x"] = -EPS / 2
        total, between = theil_decomp(d, "x")
        self.assertAlmostEqual(total, np.log(2))
        self.assertAlmostEqual(between, 0.0)
        public = pd.read_csv(PUBLIC_RESULTS / "county_capability_v12_lambda_0p00.csv", encoding="utf-8-sig")
        self.assertEqual(int((public["region"] == "其他").sum()), 2)

    def test_eps_classification_nextafter(self):
        just_above = np.nextafter(EPS, 1.0)
        d = pd.DataFrame({"A_general": [EPS, just_above, 0, 1],
                          "critical_uplift": [EPS, just_above, 1, 0]})
        self.assertEqual(classify(d).tolist(), ["dual_beyond", "dual_covered",
                                                "critical_only", "general_covered_critical_beyond"])

    def test_five_public_county_contracts(self):
        reference = None
        previous = None
        for lam in LAMBDAS:
            d = pd.read_csv(PUBLIC_RESULTS / f"county_capability_v12_lambda_{lambda_tag(lam)}.csv",
                            encoding="utf-8-sig", dtype={"county_code": str})
            self.assertEqual(len(d), 2848)
            self.assertTrue(d["county_code"].is_unique)
            self.assertLess(np.max(np.abs(d["critical_uplift"] - d["A_crit"] + d["A_general"])), 1e-18)
            self.assertGreaterEqual(d["critical_uplift"].min(), -EPS)
            for c in ["cover_general", "cover_crit", "cover_any_sp"]:
                self.assertTrue(d[c].between(0, 1).all())
            if reference is None:
                reference = d
            else:
                self.assertTrue(d["county_code"].equals(reference["county_code"]))
                np.testing.assert_array_equal(d["A_general"], reference["A_general"])
                self.assertTrue(np.all(d["A_crit"] >= previous["A_crit"] - EPS))
            previous = d

    def test_key_values_two_estimands_and_673p75(self):
        s = pd.read_csv(PUBLIC_RESULTS / "scenario_summary_v12.csv", encoding="utf-8-sig")
        self.assertEqual(s["lambda"].tolist(), LAMBDAS)
        np.testing.assert_allclose(s["county_classified_no_uplift_population"],
            [540232157.49, 464439711.88, 426892923.22, 236514047.85, 236514047.85], atol=0.01, rtol=0)
        np.testing.assert_allclose(s["grid_no_uplift_population"],
            [695410458.15, 639060559.35, 602611374.75, 436872720.40, 436872046.65], atol=0.01, rtol=0)
        self.assertAlmostEqual(s.loc[3, "grid_no_uplift_population"] - s.loc[4, "grid_no_uplift_population"], 673.75, places=8)
        self.assertTrue(np.all(np.diff(s["grid_uplift_population"]) >= 0))
        self.assertTrue(np.all(np.diff(s["grid_no_uplift_population"]) <= 0))
        self.assertTrue((s["general_flip_counties"] == 0).all())

    def test_flips_and_both_spearman_estimands(self):
        s = pd.read_csv(PUBLIC_RESULTS / "scenario_summary_v12.csv", encoding="utf-8-sig").set_index("lambda")
        main = pd.read_csv(PUBLIC_RESULTS / "county_capability_v12_lambda_1p00.csv", encoding="utf-8-sig")
        self.assertEqual(s["uplift_flip_counties"].tolist(), [608, 457, 394, 0, 0])
        for lam in LAMBDAS:
            d = pd.read_csv(PUBLIC_RESULTS / f"county_capability_v12_lambda_{lambda_tag(lam)}.csv", encoding="utf-8-sig")
            rho = stats.spearmanr(d["critical_uplift"], main["critical_uplift"]).statistic
            score_rho = stats.spearmanr(d["A_crit"], main["A_crit"]).statistic
            self.assertAlmostEqual(rho, s.loc[lam, "spearman_uplift_vs_main"], places=14)
            self.assertAlmostEqual(score_rho, s.loc[lam, "spearman_A_crit_vs_main"], places=14)
            flips = ((d["critical_uplift"] > EPS) != (main["critical_uplift"] > EPS)).sum()
            self.assertEqual(int(flips), int(s.loc[lam, "uplift_flip_counties"]))

    def test_grid_endpoints_and_inequality_outputs(self):
        a = pd.read_csv(PUBLIC_RESULTS / "grid_audit_v12.csv", encoding="utf-8-sig")
        self.assertEqual(len(a), 6)
        self.assertTrue(a["endpoint_pass"].all())
        self.assertTrue((a["lambda1_vs_v7_main_not_close_cells"] == 0).all())
        self.assertTrue((a["lambda0_vs_v7_confonly_not_close_cells"] == 0).all())
        self.assertTrue((a["substantive_monotonic_violations"] == 0).all())
        i = pd.read_csv(PUBLIC_RESULTS / "inequality_v12.csv", encoding="utf-8-sig")
        self.assertEqual(len(i), 45)
        self.assertTrue(np.isfinite(i["gini"]).all())
        self.assertTrue(np.allclose(i["theil"], i["between_region"] + i["within_region"], atol=1e-12))

    def test_specialty_and_grid_coverage_contracts(self):
        specialty = pd.read_csv(PUBLIC_RESULTS / "specialty_scenario_summary_v12.csv", encoding="utf-8-sig")
        self.assertEqual(len(specialty), 30)
        self.assertGreaterEqual(specialty["min_county_A_combined_minus_general"].min(), -EPS)
        coverage = pd.read_csv(PUBLIC_RESULTS / "grid_specialty_coverage_v12.csv", encoding="utf-8-sig")
        self.assertEqual(len(coverage), 86610)
        self.assertEqual(set(coverage["level"]), {"national", "region", "province", "county"})
        for lam in LAMBDAS:
            part = coverage[coverage["lambda"] == lam]
            self.assertEqual(len(part[part["level"] == "county"]), 2848 * 6)
            self.assertTrue(part["covered_share"].between(0, 1).all())
            self.assertTrue(part["general_covered_share"].between(0, 1).all())

    def test_typology_migration_geography_and_distribution(self):
        typ = pd.read_csv(PUBLIC_RESULTS / "county_typology_v12.csv", encoding="utf-8-sig")
        migration = pd.read_csv(PUBLIC_RESULTS / "typology_migration_v12.csv", encoding="utf-8-sig")
        geo = pd.read_csv(PUBLIC_RESULTS / "scenario_geographic_v12.csv", encoding="utf-8-sig")
        dist = pd.read_csv(PUBLIC_RESULTS / "within_county_coverage_distribution_v12.csv", encoding="utf-8-sig")
        self.assertEqual(len(typ), 780)
        self.assertEqual(len(migration), 80)
        self.assertEqual(len(geo), 195)
        self.assertEqual(len(dist), 675)
        for lam in LAMBDAS:
            national = typ[(typ["lambda"] == lam) & (typ["level"] == "national")]
            self.assertEqual(int(national["counties"].sum()), 2848)
            self.assertEqual(int(migration[migration["lambda"] == lam]["counties"].sum()), 2848)
            g = geo[geo["lambda"] == lam]
            for level in ["region", "province"]:
                self.assertEqual(int(g[g["level"] == level]["counties"].sum()), 2848)

    def test_lambda1_and_v11_b2_regression(self):
        one = pd.read_csv(PUBLIC_RESULTS / "county_capability_v12_lambda_1p00.csv", encoding="utf-8-sig")
        old = pd.read_csv(PUBLIC_RESULTS / "county_capability_v11.csv", encoding="utf-8-sig")
        for col in ["A_general", "A_crit", "critical_uplift"] + [f"A_{sp}" for sp in SPS]:
            self.assertTrue(np.allclose(one[col], old[col], rtol=1e-12, atol=1e-18), col)
        v11 = pd.read_csv(PUBLIC_RESULTS / "scenario_summary_v11.csv", encoding="utf-8-sig").set_index("scenario")
        self.assertEqual(float(v11.loc["evidencemiss_paired", "uplift_flip_rate"]), 0.0)
        self.assertAlmostEqual(v11.loc["evidencemiss_paired", "spearman_uplift_vs_main"], 0.9980397595872235, places=15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
