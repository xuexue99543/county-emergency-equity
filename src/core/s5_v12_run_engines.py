# -*- coding: utf-8 -*-
"""Run only new v12 Ga2SFCA grids; all frozen v7/v11 outputs stay unchanged."""
from pathlib import Path
import os
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
ENGINE = PROJECT / "src" / "core" / "s5_ga2sfca_engine.py"
PY = Path(sys.executable)
RESTRICTED_ROOT = Path(os.environ.get("RESTRICTED_DATA_ROOT", PROJECT / "restricted_data"))
REL_RESULTS = Path("results")
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def tag(lam):
    return f"{lam:.2f}".replace(".", "p")


def runs():
    for sp in SPS:
        for lam in LAMBDAS:
            t = tag(lam)
            yield sp, lam, t, f"supply_v12_{sp}_lambda_{t}.csv"


def main():
    jobs = list(runs())
    selected = os.environ.get("V12_ONLY", "").strip()
    if selected:
        wanted = set(selected.split(","))
        jobs = [j for j in jobs if f"{j[0]}:{j[2]}" in wanted]
    print(f"TOTAL NEW RUNS: {len(jobs)}", flush=True)
    started = time.time()
    for i, (sp, lam, t, supply) in enumerate(jobs, 1):
        out = f"grid_acc_v12_{sp}_lambda_{t}.csv"
        if (RESTRICTED_ROOT / "results" / out).exists() and os.environ.get("V12_OVERWRITE") != "1":
            print(f"[{i}/{len(jobs)}] SKIP existing {out}", flush=True)
            continue
        cmd = [str(PY), str(ENGINE), str(REL_RESULTS / supply), str(REL_RESULTS / out),
               "--d0", "60", "--decay", "gauss", "--tag", f"v12_{sp}_lambda_{t}"]
        print(f"[{i}/{len(jobs)}] RUN {sp} lambda={lam}", flush=True)
        subprocess.run(cmd, check=True)
    print(f"ALL_DONE minutes={(time.time()-started)/60:.2f}", flush=True)


if __name__ == "__main__":
    main()
