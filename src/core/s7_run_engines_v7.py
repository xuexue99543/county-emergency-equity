import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""S7-v7: 顺序运行 GA2SFCA 引擎（主分析 + L2 敏感性全组）"""
import subprocess, sys, time

PY = sys.executable
ENG = str(PROJECT_ROOT / "src/core/s5_ga2sfca_engine.py")
R = "2026-12-29_ijeqh-county-prehospital-capability-gap/results"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]

RUNS = []
for sp in SPS:
    RUNS.append((f"supply_v7_{sp}.csv", f"grid_acc_v7_{sp}_d60.csv", f"v7_{sp}_main", 60, "gauss"))
for sp in SPS:
    RUNS.append((f"supply_v7_{sp}_l0only.csv", f"grid_acc_v7_{sp}_l0only.csv", f"v7_{sp}_l0only", 60, "gauss"))
for sp in SPS:
    RUNS.append((f"supply_v7_{sp}_confonly.csv", f"grid_acc_v7_{sp}_confonly.csv", f"v7_{sp}_confonly", 60, "gauss"))
for sp in SPS:
    RUNS.append((f"supply_v7_{sp}_downw.csv", f"grid_acc_v7_{sp}_downw.csv", f"v7_{sp}_downw", 60, "gauss"))
for sp in SPS:
    RUNS.append((f"supply_v7_{sp}_evidencemiss.csv", f"grid_acc_v7_{sp}_evidencemiss.csv", f"v7_{sp}_evmiss", 60, "gauss"))
for sp in SPS:
    RUNS.append((f"supply_v7_{sp}_poionly.csv", f"grid_acc_v7_{sp}_poionly.csv", f"v7_{sp}_poionly", 60, "gauss"))
for sp in ["emergency_medicine", "neurology"]:
    RUNS.append((f"supply_v7_{sp}_cqmuni.csv", f"grid_acc_v7_{sp}_cqmuni.csv", f"v7_{sp}_cqmuni", 60, "gauss"))

print(f"TOTAL RUNS: {len(RUNS)}", flush=True)
t_all = time.time()
for k, (sup, out, tag, d0, decay) in enumerate(RUNS, 1):
    t0 = time.time()
    r = subprocess.run([PY, ENG, f"{R}/{sup}", f"{R}/{out}",
                        "--d0", str(d0), "--decay", decay, "--tag", tag])
    if r.returncode != 0:
        print(f"FAILED {tag}", flush=True)
        sys.exit(1)
    print(f"[{k}/{len(RUNS)}] {tag} done in {time.time()-t0:.0f}s", flush=True)
print(f"ALL_DONE in {(time.time()-t_all)/60:.1f} min", flush=True)
