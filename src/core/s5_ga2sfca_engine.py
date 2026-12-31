import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""S5 Step6: 能力加权 Ga2SFCA 主引擎（可复用）。
用法: python s5_ga2sfca_engine.py <supply_csv> <out_csv> [--d0 60] [--supply-col S] [--weight-col w]
- 需求: data_store/raw/worldpop_chn_2020_1km_grid.csv (10.83M 1km 网格)
- 距离: 大圆距离(3D 单位球 cKDTree), 经 technical_validation 校准(60min≈61km)
- 衰减: 高斯 f(d)=[exp(-0.5(d/d0)^2)-exp(-0.5)]/[1-exp(-0.5)], d<=d0
- 两遍: D_j=Σ pop f(d); A_i=Σ (S_j w_j/D_j) f(d_ij); D_j=0 → c_j=0
"""
import sys, time, argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

BASE = str(RESTRICTED_ROOT)
EARTH_R = 6371.0

def to_xyz(lon, lat):
    lo = np.radians(lon); la = np.radians(lat)
    return np.column_stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)])

def chord(r_km):
    return 2.0 * np.sin((r_km / EARTH_R) / 2.0)

def gc_dist_km(lon1, lat1, lon2_arr, lat2_arr):
    lo1, la1 = np.radians(lon1), np.radians(lat1)
    lo2, la2 = np.radians(lon2_arr), np.radians(lat2_arr)
    dl = la2 - la1; dn = lo2 - lo1
    a = np.sin(dl/2)**2 + np.cos(la1)*np.cos(la2)*np.sin(dn/2)**2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def gauss(d, d0):
    f = (np.exp(-0.5 * (d / d0) ** 2) - np.exp(-0.5)) / (1 - np.exp(-0.5))
    return np.clip(f, 0, 1)

DECAY = "gauss"
def decayf(d, d0):
    if DECAY == "binary":
        return (d <= d0).astype(np.float64)
    return gauss(d, d0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("supply"); ap.add_argument("out")
    ap.add_argument("--d0", type=float, default=60.0)
    ap.add_argument("--supply-col", default="S")
    ap.add_argument("--weight-col", default="w")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--decay", default="gauss", choices=["gauss", "binary"])
    a = ap.parse_args()
    d0 = a.d0
    global DECAY
    DECAY = a.decay

    grid = pd.read_csv(f"{BASE}/raw/worldpop_chn_2020_1km_grid.csv")
    sup = pd.read_csv(f"{BASE}/{a.supply}", encoding="utf-8-sig")
    sup = sup[(sup["lng"].notna()) & (sup["lat"].notna())]
    sup = sup[(sup["lng"] >= 73) & (sup["lng"] <= 135.5) & (sup["lat"] >= 17.5) & (sup["lat"] <= 53.8)]
    print(f"[{a.tag}] grid={len(grid):,} supply={len(sup):,} d0={d0}", flush=True)

    gxyz = to_xyz(grid.lon.values, grid.lat.values)
    sxyz = to_xyz(sup.lng.values, sup.lat.values)
    r = chord(d0)
    pop = grid["pop"].values.astype(np.float64)

    t0 = time.time()
    tree_g = cKDTree(gxyz)
    tree_s = cKDTree(sxyz)
    print(f"[{a.tag}] trees built {time.time()-t0:.0f}s", flush=True)

    S = sup[a.supply_col].values.astype(np.float64) if a.supply_col in sup.columns else np.ones(len(sup))
    W = sup[a.weight_col].values.astype(np.float64) if a.weight_col in sup.columns else np.ones(len(sup))
    SW = S * W

    # ---- Pass 1: D_j ----
    D = np.zeros(len(sup))
    glon = grid.lon.values; glat = grid.lat.values
    slon = sup.lng.values; slat = sup.lat.values
    t0 = time.time()
    for j in range(len(sup)):
        idx = tree_g.query_ball_point(sxyz[j], r)
        if not idx:
            continue
        ii = np.asarray(idx, dtype=np.int64)
        d = gc_dist_km(slon[j], slat[j], glon[ii], glat[ii])
        D[j] = (pop[ii] * decayf(d, d0)).sum()
        if (j+1) % 20000 == 0:
            print(f"[{a.tag}] pass1 {j+1}/{len(sup)} {time.time()-t0:.0f}s", flush=True)
    print(f"[{a.tag}] pass1 done {time.time()-t0:.0f}s; D>0: {(D>0).sum()}/{len(sup)}", flush=True)

    C = np.where(D > 0, SW / np.where(D > 0, D, 1), 0.0)

    # ---- Pass 2: A_i ----
    A = np.zeros(len(grid))
    t0 = time.time()
    for j in range(len(sup)):
        if C[j] == 0:
            continue
        idx = tree_g.query_ball_point(sxyz[j], r)
        if not idx:
            continue
        ii = np.asarray(idx, dtype=np.int64)
        d = gc_dist_km(slon[j], slat[j], glon[ii], glat[ii])
        A[ii] += C[j] * decayf(d, d0)
        if (j+1) % 20000 == 0:
            print(f"[{a.tag}] pass2 {j+1}/{len(sup)} {time.time()-t0:.0f}s", flush=True)
    print(f"[{a.tag}] pass2 done {time.time()-t0:.0f}s", flush=True)

    out = grid.copy()
    out["A"] = A
    out.to_csv(f"{BASE}/{a.out}", index=False)
    print(f"[{a.tag}] saved {a.out}; A mean={A.mean():.5f} median={np.median(A):.5f} nonzero={np.mean(A>0)*100:.1f}%", flush=True)

if __name__ == "__main__":
    main()
