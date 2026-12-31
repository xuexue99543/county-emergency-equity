import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""S7-v7 L2 复验（同权主分析 + 定位精度提升后）
A  功能认证正交校验（卒中中心 2810 家独立源）：主分析 + poionly 高精度子集
B  重庆市级 18 条局部偏误示范
C  建设型三档区间（confonly / downw / main=同权）
D  科室证据缺失扰动
三层验证（L1 构念对齐 / L2 千县工程 / L3 独立性）
"""
import numpy as np
import pandas as pd
import psycopg2
from scipy import stats
from sklearn.metrics import cohen_kappa_score

BASE = str(RESTRICTED_ROOT)
R = f"{BASE}/2026-12-29_ijeqh-county-prehospital-capability-gap/results/"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]

cmap = pd.read_csv(R + "grid_county_map.csv")
pop = pd.read_csv(f"{BASE}/raw/worldpop_chn_2020_1km_grid.csv")[["pop"]]
grid = cmap.copy()
grid["pop"] = pop.values[grid["grid_idx"].values]
grid = grid[grid["county_code"].notna()].reset_index(drop=True)
grid["county_code"] = grid["county_code"].astype(str).str.replace(r"\.0$", "", regex=True)


def load_col(f):
    return pd.read_csv(R + f)[["A"]]["A"].values[grid["grid_idx"].values]


def county_pw(v):
    grid["_v"] = v
    return grid.groupby("county_code").apply(
        lambda d: np.average(d["_v"], weights=d["pop"]) if d["pop"].sum() > 0 else np.nan,
        include_groups=False)


agg = pd.read_csv(R + "county_capability_v7.csv", dtype={"county_code": str}).set_index("county_code")
out = []

# 浮点尘埃阈值：uplift 在 |1e-15| 内视为零（无 L1 供给的县 A_crit==A_general，重算有 1e-22 量级噪声）
EPS = 1e-15

# ---------- A 功能认证正交校验（主分析 + poionly） ----------
for tag, suff in [("main", "d60"), ("poionly", "poionly")]:
    vals = {sp: county_pw(load_col(f"grid_acc_v7_{sp}_{suff}.csv")) for sp in SPS}
    ac = pd.DataFrame(vals).mean(axis=1)
    v = pd.DataFrame({"a": ac, "s": agg["A_stroke"]}).dropna()
    v = v[(v["a"] > 0) & (v["s"] > 0)]
    rho_a, p_a = stats.spearmanr(v["a"], v["s"])
    b1 = (ac > 0).astype(int)
    b2 = (agg["A_stroke"] > 0).astype(int)
    kappa = cohen_kappa_score(b1, b2)
    n_top = int(len(agg) * 0.2)
    low1 = set(ac.nsmallest(n_top).index)
    low2 = set(agg["A_stroke"].nsmallest(n_top).index)
    overlap = len(low1 & low2) / n_top
    print(f"[A-{tag}] n={len(v)}, Spearman rho={rho_a:.3f} (p={p_a:.2e}), "
          f"kappa={kappa:.3f}, Top20%交集={overlap:.1%}")
    out.append({"module": f"A_stroke_{tag}", "metric": "spearman", "value": round(rho_a, 3), "pass": rho_a >= 0.7})
    out.append({"module": f"A_stroke_{tag}", "metric": "coverage_kappa", "value": round(kappa, 3), "pass": kappa >= 0.6})
    out.append({"module": f"A_stroke_{tag}", "metric": "top20_overlap", "value": round(overlap, 3), "pass": overlap >= 0.6})

# ---------- B 重庆市级偏误 ----------
for sp in ["emergency_medicine", "neurology"]:
    a0 = county_pw(load_col(f"grid_acc_v7_{sp}_d60.csv"))
    a1 = county_pw(load_col(f"grid_acc_v7_{sp}_cqmuni.csv"))
    cq = a0.index.str.startswith("50")
    dd = (a1[cq] - a0[cq]).fillna(0)
    n_chg = int((dd > 1e-12).sum())
    print(f"[B] 重庆市级 {sp}: 受影响县 {n_chg}/{int(cq.sum())}, A 最大增量 {dd.max():.6f}")
    out.append({"module": "B_cq_municipal", "metric": f"{sp}_counties_changed", "value": n_chg, "pass": None})

# ---------- C 建设型三档区间 ----------
ac_main = agg["A_crit"]
for tag, fname in [("confonly", "confonly"), ("downw", "downw")]:
    vals = {sp: county_pw(load_col(f"grid_acc_v7_{sp}_{fname}.csv")) for sp in SPS}
    ac = pd.DataFrame(vals).mean(axis=1)
    uplift = (ac - agg["A_general"]).fillna(0)
    gap_pop = agg.loc[uplift <= EPS, "pop"].sum() / 1e8
    rho, _ = stats.spearmanr(ac, ac_main)
    print(f"[C] {tag:9s}: A_crit 均值={ac.mean():.6f}, 危重增量缺如人口={gap_pop:.3f}亿, rho vs main={rho:.4f}")
    out.append({"module": "C_build_status", "metric": f"{tag}_critical_gap_pop_yi", "value": round(gap_pop, 3), "pass": None})
    out.append({"module": "C_build_status", "metric": f"{tag}_vs_main_rho", "value": round(rho, 4), "pass": rho >= 0.9})
uplift_m = (ac_main - agg["A_general"]).fillna(0)
gap_main = agg.loc[uplift_m <= EPS, "pop"].sum() / 1e8
print(f"[C] main(同权): 危重增量缺如人口={gap_main:.3f}亿")
out.append({"module": "C_build_status", "metric": "main_critical_gap_pop_yi", "value": round(gap_main, 3), "pass": None})

# ---------- D 证据缺失扰动 ----------
vals = {sp: county_pw(load_col(f"grid_acc_v7_{sp}_evidencemiss.csv")) for sp in SPS}
ac_d = pd.DataFrame(vals).mean(axis=1)
rho_d, _ = stats.spearmanr(ac_d, ac_main)
uplift_d = (ac_d - agg["A_general"]).fillna(0)
flip = np.mean((uplift_d > EPS).astype(int) != (uplift_m > EPS).astype(int))
print(f"[D] 证据缺失扰动: rho={rho_d:.4f}, 覆盖翻转率={flip:.3%}")
out.append({"module": "D_evidence_missing", "metric": "spearman_vs_main", "value": round(rho_d, 4), "pass": rho_d >= 0.7})
out.append({"module": "D_evidence_missing", "metric": "coverage_flip_rate", "value": round(float(flip), 4), "pass": None})

# ---------- 三层验证 ----------
qconn = psycopg2.connect(host="localhost", port=5432, dbname="geo_health",
                         user="postgres", password=os.environ["PGPASSWORD"], connect_timeout=5)
cnty = pd.read_sql('select "区划码"::text as county_code, "县级" as name from accessibility.shp_acc_county', qconn)
qconn.close()
sub = agg.dropna(subset=["A_neurology", "A_neurosurgery", "A_stroke"])
sub = sub[sub["A_stroke"] > 0]
nstro = (sub["A_neurology"] + sub["A_neurosurgery"]) / 2
rho1, p1 = stats.spearmanr(nstro, sub["A_stroke"])
rho1b, _ = stats.spearmanr(sub["A_crit"], sub["A_stroke"])
rho1c, _ = stats.spearmanr(sub["A_cardiology"], sub["A_stroke"])
print(f"\n[L1 构念对齐] (神内+神外)/2 vs A_stroke rho={rho1:.3f}; A_crit rho={rho1b:.3f}; 心内对照 rho={rho1c:.3f}")
out.append({"module": "3layer_L1", "metric": "neuro_vs_stroke", "value": round(rho1, 3), "pass": rho1 > 0.5})

qx = pd.read_csv(f"{BASE}/raw/qianxian/qianxian_hospitals.csv", encoding="utf-8-sig", dtype=str)
name2code = {}
for _, r in cnty.iterrows():
    name2code.setdefault(r["name"], r["county_code"])
qx_codes = {name2code[c] for c in qx["county"].dropna().unique() if c in name2code}
a2 = agg.copy()
a2["is_qx"] = a2.index.isin(qx_codes)
gap_type = "general_covered_critical_beyond"
a = int((a2["is_qx"] & (a2["typology"] == gap_type)).sum())
b = int((a2["is_qx"] & (a2["typology"] != gap_type)).sum())
c_ = int((~a2["is_qx"] & (a2["typology"] == gap_type)).sum())
d_ = int((~a2["is_qx"] & (a2["typology"] != gap_type)).sum())
odds, p_f = stats.fisher_exact([[a, b], [c_, d_]])
print(f"[L2 政策一致性] 千县工程缺口型 {a}/{a+b} vs 其他 {c_}/{c_+d_}, OR={odds:.2f}, p={p_f:.2e}")
out.append({"module": "3layer_L2", "metric": "qianxian_gap_OR", "value": round(odds, 2), "pass": p_f < 0.05})

rho3, _ = stats.spearmanr(agg["A_crit"], agg["A_tert"])
print(f"[L3 独立性] A_crit vs A_tert rho={rho3:.3f}")
out.append({"module": "3layer_L3", "metric": "A_crit_vs_A_tert", "value": round(rho3, 3), "pass": None})

pd.DataFrame(out).to_csv(R + "l2_validation_v7.csv", index=False, encoding="utf-8-sig")
print("\nsaved l2_validation_v7.csv")
