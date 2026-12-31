# -*- coding: utf-8 -*-
"""Compatibility entry point for v11 validation.

The v7 unpaired evidence-missing uplift calculation and the duplicate
Thousand-County implementation are retired. Run s5_v11_analyze.py first;
that module is the single source for paired scenarios, all-eligible Spearman
statistics, the five name fixes, Fisher's exact test and the 2x2 table.
"""
from pathlib import Path
import os
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get("RESTRICTED_DATA_ROOT", PROJECT_ROOT / "restricted_data"))
R = RESTRICTED_ROOT / "results"


def main():
    external = pd.read_csv(R / "external_validation_v11.csv", encoding="utf-8-sig")
    qx = pd.read_csv(R / "qianxian_validation_v11.csv", encoding="utf-8-sig")
    assert len(external) > 0 and len(qx) == 1
    assert {"n", "spearman_rho", "estimand"}.issubset(external.columns)
    assert {"odds_ratio", "fisher_exact_two_sided_p", "or_ci95_low", "or_ci95_high"}.issubset(qx.columns)
    # The legacy output name is deliberately not regenerated: v10 rho=.46 and
    # flip=26.8% were based on an unpaired baseline and are withdrawn.
    print(external.to_string(index=False))
    print(qx.drop(columns=["name_fixes"], errors="ignore").to_string(index=False))
    print("PASS: v11 validation outputs present; legacy unpaired path retired")


if __name__ == "__main__":
    main()
