import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""S7-v7 县级聚合：L0 一般急救底座 x L0+L1 危重急救（6专科均值，同权口径）"""
import numpy as np
import pandas as pd
import psycopg2

BASE = str(RESTRICTED_ROOT)
R = f"{BASE}/results/"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
EPS = 1e-15

cmap = pd.read_csv(R + "grid_county_map.csv")
pop = pd.read_csv(f"{BASE}/raw/worldpop_chn_2020_1km_grid.csv")[["pop"]]
grid = cmap.copy()
grid["pop"] = pop.values[grid["grid_idx"].values]
grid = grid[grid["county_code"].notna()].reset_index(drop=True)
grid["county_code"] = grid["county_code"].astype(str).str.replace(r"\.0$", "", regex=True)


def load_col(f, nm):
    return pd.read_csv(R + f)[["A"]].rename(columns={"A": nm})[nm].values[grid["grid_idx"].values]


for sp in SPS:
    grid[f"sp_{sp}"] = load_col(f"grid_acc_v7_{sp}_d60.csv", f"sp_{sp}")
    grid[f"l0_{sp}"] = load_col(f"grid_acc_v7_{sp}_l0only.csv", f"l0_{sp}")
grid["A_stroke"] = load_col("grid_acc_cert_wlvl_d60.csv", "A_stroke")
grid["A_tert"] = load_col("grid_acc_tert_eq_d60.csv", "A_tert")
grid["_combined"] = grid[[f"sp_{sp}" for sp in SPS]].mean(axis=1)
grid["_general"] = grid[[f"l0_{sp}" for sp in SPS]].mean(axis=1)
grid["_any_sp"] = grid[[f"sp_{sp}" for sp in SPS]].gt(EPS).any(axis=1)


def pw(d, v):
    return np.average(d[v], weights=d["pop"]) if d["pop"].sum() > 0 else np.nan


agg = grid.groupby("county_code").apply(
    lambda d: pd.Series({
        "county_name": d["county_name"].iloc[0],
        "pop": d["pop"].sum(),
        **{f"A_{sp}": pw(d, f"sp_{sp}") for sp in SPS},
        **{f"L0_{sp}": pw(d, f"l0_{sp}") for sp in SPS},
        "A_stroke": pw(d, "A_stroke"),
        "A_tert": pw(d, "A_tert"),
        **{f"cover_{sp}": np.average(d[f"sp_{sp}"] > EPS, weights=d["pop"]) for sp in SPS},
        "cover_general": np.average(d["_general"] > EPS, weights=d["pop"]),
        "cover_crit": np.average(d["_combined"] > EPS, weights=d["pop"]),
        "cover_any_sp": np.average(d["_any_sp"], weights=d["pop"]),
    }), include_groups=False).reset_index()

sp_cols = [f"A_{sp}" for sp in SPS]
l0_cols = [f"L0_{sp}" for sp in SPS]
agg["A_crit"] = agg[sp_cols].mean(axis=1)
agg["A_general"] = agg[l0_cols].mean(axis=1)
agg["critical_uplift"] = agg["A_crit"] - agg["A_general"]

conn = psycopg2.connect(host="localhost", port=5432, dbname="geo_health",
                        user="postgres", password=os.environ["PGPASSWORD"], connect_timeout=5)
cnty = pd.read_sql('select "区划码"::text as county_code, "县级" as name, "地级" as city, "省级" as province, '
                   'ST_Area(geom::geography)/1e6 as area_km2 from accessibility.shp_acc_county', conn)
conn.close()
cnty["county_code"] = cnty["county_code"].str.strip()
agg = agg.merge(cnty, on="county_code", how="left")
agg["pop_density"] = agg["pop"] / agg["area_km2"]
region_map = {"东部": ["北京", "天津", "河北", "上海", "江苏", "浙江", "福建", "山东", "广东", "海南"],
              "中部": ["山西", "安徽", "江西", "河南", "湖北", "湖南"],
              "西部": ["内蒙古", "广西", "重庆", "四川", "贵州", "云南", "西藏", "陕西", "甘肃", "青海", "宁夏", "新疆"],
              "东北": ["辽宁", "吉林", "黑龙江"]}
agg["region"] = agg["province"].map(lambda p: next((k for k, vs in region_map.items() if any(x in str(p) for x in vs)), "其他"))


def typ(r):
    a, b = r["A_general"] > EPS, r["critical_uplift"] > EPS
    if a and b: return "dual_covered"
    if a and not b: return "general_covered_critical_beyond"
    if not a and b: return "critical_only"
    return "dual_beyond"


agg["typology"] = agg.apply(typ, axis=1)
t = agg.groupby("typology").agg(counties=("county_code", "size"), pop=("pop", "sum")).reset_index()
t["pop_share"] = (t["pop"] / t["pop"].sum() * 100).round(1)
t["county_share"] = (t["counties"] / t["counties"].sum() * 100).round(1)
print("=== 县域四型 v7 (同权主分析) ===")
print(t.to_string(index=False))
print("\nA_general>EPS 县分类人口:", round(agg.loc[agg["A_general"] > EPS, "pop"].sum() / 1e8, 3), "亿")
print("A_crit>EPS 县分类人口:", round(agg.loc[agg["A_crit"] > EPS, "pop"].sum() / 1e8, 3), "亿")
print("县均值无增量分类人口:", round(agg.loc[agg["critical_uplift"] <= EPS, "pop"].sum() / 1e8, 3), "亿")


def gini(x, w_):
    i = np.argsort(x); x, w_ = np.asarray(x, float)[i], np.asarray(w_, float)[i]
    cw = np.cumsum(w_); cx = np.cumsum(x * w_)
    if cw[-1] == 0 or cx[-1] == 0: return np.nan
    cw = np.insert(cw / cw[-1], 0, 0.0); cx = np.insert(cx / cx[-1], 0, 0.0)
    return max(0.0, 1 - 2 * np.trapezoid(cx, cw))


def theil_decomp(df, val, grp):
    x, w_ = df[val].values, df["pop"].values
    mu = np.average(x, weights=w_)
    if mu <= 0: return np.nan, np.nan
    p_ = w_ / w_.sum()
    T = np.sum(p_ * (x / mu) * np.log(np.where(x > 0, x / mu, 1e-12)))
    B = 0.0
    for _, d in df.groupby(grp):
        wg, xg = d["pop"].values, d[val].values
        mug = np.average(xg, weights=wg)
        B += (wg.sum() / w_.sum()) * (mug / mu) * np.log(max(mug / mu, 1e-12))
    return T, B


ineq = []
for col in ["A_general", "A_crit", "critical_uplift"] + sp_cols + ["A_stroke", "A_tert"]:
    g = gini(agg[col].values, agg["pop"].values)
    T, B = theil_decomp(agg, col, "region")
    ineq.append({"measure": col, "gini": round(g, 3), "theil": round(T, 3),
                 "between_share": round(B / T, 3) if T and T > 0 else None})
print("\n=== 不平等测度 v7 ===")
print(pd.DataFrame(ineq).to_string(index=False))
pd.DataFrame(ineq).to_csv(R + "inequality_v7.csv", index=False, encoding="utf-8-sig")

rows = []
for sp in SPS:
    col = f"A_{sp}"
    rows.append({"specialty": sp, "counties_covered": int((agg[col] > EPS).sum()),
                 "pop_covered_share": round(np.average(agg[f"cover_{sp}"], weights=agg["pop"]), 3),
                 "gini": round(gini(agg[col].values, agg["pop"].values), 3)})
pd.DataFrame(rows).to_csv(R + "per_specialty_stats_v7.csv", index=False, encoding="utf-8-sig")

import geopandas as gpd
from libpysal.weights import Queen
from esda import Moran
conn = psycopg2.connect(host="localhost", port=5432, dbname="geo_health",
                        user="postgres", password=os.environ["PGPASSWORD"], connect_timeout=5)
gdf = gpd.read_postgis('select "区划码"::text as county_code, geom from accessibility.shp_acc_county',
                       conn, geom_col="geom")
conn.close()
gdf["county_code"] = gdf["county_code"].str.strip()
gj = gdf.merge(agg[["county_code", "A_crit"]], on="county_code", how="inner").dropna(subset=["A_crit"])
w = Queen.from_dataframe(gj); w.transform = "r"
mi = Moran(np.log1p(gj["A_crit"].values), w, permutations=999)
print(f"\nMoran's I(A_crit, log1p): I={mi.I:.3f}, p_sim={mi.p_sim:.4f}")

agg.to_csv(R + "county_capability_v7.csv", index=False, encoding="utf-8-sig")
print("saved county_capability_v7.csv")
