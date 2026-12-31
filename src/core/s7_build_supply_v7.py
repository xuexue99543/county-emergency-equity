import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""S7-v7: 由派生表 v7 生成 L0+L1 分专科供给及敏感性版本
主分析 main:    建设与确认同权（W_L1 national 1.4 / provincial 1.2），w_final=max(w_general,w_critical)
S1 confonly:    建设项目退回 L0 权重（无 L0 证据则剔除）
S2 downw:       建设项目降权（national 1.1 / provincial 1.0，即 v6 主分析口径）
S3 evidencemiss:主分析 + 无科室证据的二/三级综合医院按等级先验纳入
B  cqmuni:      主分析 + 重庆市级 18 条（局部偏误示范）
P  poionly:     主分析但仅保留高置信定位（poi_* / ks_match_v4*）医院
L0 l0only:      主分析同一医院集合，权重仅取 w_general
"""
import psycopg2
import pandas as pd

DB = dict(host="localhost", port=5432, dbname="geo_health", user="postgres", password=os.environ["PGPASSWORD"])
RES = str(RESTRICTED_ROOT) + "/results"
RAW = str(RESTRICTED_ROOT) + "/raw/key_specialty"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
W_L0 = {"三级": 0.8, "二级": 0.5, "一级": 0.3}
W_L1_EQ = {"national": 1.4, "provincial": 1.2}
W_L1_DW = {"national": 1.1, "provincial": 1.0}
PRECISE_PREFIX = ("poi_", "ks_match_v4")

c = psycopg2.connect(**DB)
sp = pd.read_sql("select * from health_stats.hospital_emergency_specialty_v7", c)
prof = pd.read_sql("select src_seq, province_std, city_raw, district_raw, hospital_name, "
                   "level_norm, hospital_type_raw, is_general, not_counted_flag, lng, lat, geo_confidence, county_code "
                   "from health_stats.hospital_emergency_profile_v7", c)
c.close()
print("derived specialty rows:", len(sp), "main included:", int(sp["included_main"].sum()))


def dump(d, name):
    out = d[["hospital_name", "lng", "lat", "w"]].copy()
    out["S"] = 1.0
    out = out.dropna(subset=["lng", "lat"])
    out = out[out["w"] > 0]
    out.to_csv(f"{RES}/{name}", index=False, encoding="utf-8-sig")
    return len(out)


ks = pd.read_csv(f"{RAW}/key_specialty_all_v10.csv", encoding="utf-8-sig", dtype=str).fillna("")
cq = ks[(ks["tier"] == "municipal") & (ks["in_scope"].isin(SPS))]
km = pd.read_csv(f"{RES}/ks_match_v4.csv", encoding="utf-8-sig", dtype=str).fillna("")
cq_coord = km.drop_duplicates("hospital").set_index("hospital")[["lng", "lat"]]
print("重庆市级条目:", len(cq), "有坐标:", cq["hospital"].isin(cq_coord.index).sum())

for sp_ in SPS:
    d = sp[(sp["specialty"] == sp_) & sp["included_main"]].copy()
    d["w"] = d["w_final"]
    n_main = dump(d, f"supply_v7_{sp_}.csv")

    # L0 only
    d0 = d[d["w_general"] > 0].copy()
    d0["w"] = d0["w_general"]
    n_l0 = dump(d0, f"supply_v7_{sp_}_l0only.csv")

    # S1 仅确认：建设项目退回 L0 权重
    d1 = d.copy()
    is_b = d1["ks_status"].eq("build")
    d1.loc[is_b, "w"] = d1.loc[is_b, "w_general"]
    n_s1 = dump(d1, f"supply_v7_{sp_}_confonly.csv")

    # S2 建设降权（v6 口径）
    d2 = d.copy()
    is_b2 = d2["ks_status"].eq("build") & d2["ks_tier"].isin(W_L1_DW)
    d2.loc[is_b2, "w"] = d2.loc[is_b2].apply(
        lambda r: max(r["w_general"], W_L1_DW[r["ks_tier"]]), axis=1)
    n_s2 = dump(d2, f"supply_v7_{sp_}_downw.csv")

    # S3 证据缺失扰动
    miss = prof[(prof["level_norm"].isin(["三级", "二级"])) & (prof["is_general"]) &
                (~prof["not_counted_flag"]) & (prof["lng"].notna()) &
                (~prof["src_seq"].isin(d["src_seq"]))]
    d3 = pd.concat([d[["hospital_name", "lng", "lat", "w"]],
                    miss.assign(w=miss["level_norm"].map(W_L0))[["hospital_name", "lng", "lat", "w"]]],
                   ignore_index=True)
    n_s3 = dump(d3, f"supply_v7_{sp_}_evidencemiss.csv")

    # P 仅高置信定位
    dp = d[d["geo_confidence"].astype(str).str.startswith(PRECISE_PREFIX)].copy()
    n_p = dump(dp, f"supply_v7_{sp_}_poionly.csv")

    # B 重庆市级示范
    cq_sp = cq[cq["in_scope"] == sp_].copy()
    rows = []
    for _, r in cq_sp.iterrows():
        if r["hospital"] in cq_coord.index:
            cc = cq_coord.loc[r["hospital"]]
            rows.append({"hospital_name": r["hospital"], "lng": float(cc["lng"]),
                         "lat": float(cc["lat"]), "w": 0.5})
    d4 = pd.concat([d[["hospital_name", "lng", "lat", "w"]], pd.DataFrame(rows)], ignore_index=True)
    n_s4 = dump(d4, f"supply_v7_{sp_}_cqmuni.csv")

    print(f"  {sp_:25s} main={n_main:5d} l0={n_l0:5d} confonly={n_s1:5d} downw={n_s2:5d} "
          f"evmiss={n_s3:5d} poionly={n_p:5d} cqmuni={n_s4:5d}")
