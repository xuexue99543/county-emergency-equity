"""Recompute headline results using only the public county-level CSV files."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results/county_capability_v7.csv", encoding="utf-8-sig", dtype={"county_code": str})
df = df[df["province"].notna() & df["typology"].notna()].copy()
for col in ["pop", "A_general", "A_crit", "critical_uplift"]:
    df[col] = pd.to_numeric(df[col], errors="raise")
EPS = 1e-15
gap = df["critical_uplift"] <= EPS
direct = gap & (df["A_general"] > 0)
regions = []
for region, g in df.groupby("region"):
    regions.append({
        "region": region,
        "population_million": round(g["pop"].sum() / 1e6, 3),
        "no_uplift_population_million": round(g.loc[g["critical_uplift"] <= EPS, "pop"].sum() / 1e6, 3),
        "no_uplift_share_percent": round(100 * g.loc[g["critical_uplift"] <= EPS, "pop"].sum() / g["pop"].sum(), 1),
    })
result = {
    "counties": int(len(df)),
    "population_million": round(df["pop"].sum() / 1e6, 3),
    "no_detected_certified_specialty_uplift": {
        "counties": int(gap.sum()),
        "population_million": round(df.loc[gap, "pop"].sum() / 1e6, 3),
        "population_share_percent": round(100 * df.loc[gap, "pop"].sum() / df["pop"].sum(), 1),
    },
    "general_covered_but_no_uplift": {
        "counties": int(direct.sum()),
        "population_million": round(df.loc[direct, "pop"].sum() / 1e6, 3),
    },
    "regional_decomposition": sorted(regions, key=lambda x: x["region"]),
}
expected = {
    "counties": 2848,
    "no_detected_certified_specialty_uplift": {"counties": 781, "population_million": 236.5, "population_share_percent": 16.4},
    "general_covered_but_no_uplift": {"counties": 625, "population_million": 221.4},
}
for key, value in expected.items():
    if isinstance(value, dict):
        for subkey, subvalue in value.items():
            observed = result[key][subkey]
            assert abs(observed - subvalue) <= (0.051 if isinstance(subvalue, float) else 0), (key, subkey, observed, subvalue)
    else:
        assert result[key] == value, (key, result[key], value)
out = ROOT / "results/open_validation_summary.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
print(f"PASS: open-data headline checks; saved {out}")
