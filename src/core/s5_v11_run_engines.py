# -*- coding: utf-8 -*-
"""Run only the new v11 Ga2SFCA grids; frozen v7 grids remain unchanged."""
from pathlib import Path
import os
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
ENGINE = PROJECT / "src" / "core" / "s5_ga2sfca_engine.py"
PY = Path(sys.executable)
REL_RESULTS = Path("results")
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]


def runs():
    for sp in SPS:
        yield sp, "evidencemiss_l0", 60, f"supply_v11_{sp}_evidencemiss_l0.csv"
        yield sp, "l1equal", 60, f"supply_v11_{sp}_l1equal.csv"
        yield sp, "alt_l0", 60, f"supply_v11_{sp}_alt_l0.csv"
        yield sp, "alt_combined", 60, f"supply_v11_{sp}_alt_combined.csv"
        yield sp, "nested", 60, f"supply_v11_{sp}_nested.csv"
        yield sp, "poionly_l0", 60, f"supply_v11_{sp}_poionly_l0.csv"
        yield sp, "l0_d48", 48, f"supply_v7_{sp}_l0only.csv"
        yield sp, "l0_d72", 72, f"supply_v7_{sp}_l0only.csv"


def main():
    jobs = list(runs())
    selected = os.environ.get("V11_ONLY", "").strip()
    if selected:
        wanted = set(selected.split(","))
        jobs = [j for j in jobs if f"{j[0]}:{j[1]}" in wanted]
    print(f"TOTAL NEW RUNS: {len(jobs)}", flush=True)
    started = time.time()
    for i, (sp, scenario, radius, supply) in enumerate(jobs, 1):
        out = f"grid_acc_v11_{sp}_{scenario}.csv"
        restricted_results = Path(os.environ.get("RESTRICTED_DATA_ROOT", PROJECT / "restricted_data")) / "results"
        if (restricted_results / out).exists() and os.environ.get("V11_OVERWRITE") != "1":
            print(f"[{i}/{len(jobs)}] SKIP existing {out}", flush=True)
            continue
        cmd = [str(PY), str(ENGINE), str(REL_RESULTS / supply), str(REL_RESULTS / out),
               "--d0", str(radius), "--decay", "gauss", "--tag", f"v11_{sp}_{scenario}"]
        print(f"[{i}/{len(jobs)}] RUN {sp} {scenario}", flush=True)
        subprocess.run(cmd, check=True)
    print(f"ALL_DONE minutes={(time.time()-started)/60:.2f}", flush=True)


if __name__ == "__main__":
    main()
