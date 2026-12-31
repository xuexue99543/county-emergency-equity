import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""S7-v7: 构建医院急救能力派生表 v7（不动原表，可复现）
与 v6 的差异：
1) 权重（用户裁决 2026-12-30）：建设项目与确认项目同权
   W_L1 = national 1.4 / provincial 1.2（不论 is_build）；build 状态仅作敏感性
2) 定位精度提升：五级高置信匹配
   poi_exact        精确名（省内唯一或同市区唯一）
   poi_exact_alias  别名精确名
   poi_contains_cd  区县池内双向包含（短名>=4，唯一/最长唯一）
   poi_stripped_cd  剥离行政区划前缀后区县/市级池内精确唯一
   poi_sim_cd       区县池内 difflib 相似度>=0.85 且次优<0.75
   兜底：county_centroid / county_centroid_weak / ks_match_v4 坐标补全
输出表：
  health_stats.hospital_emergency_profile_v7
  health_stats.hospital_emergency_specialty_v7
"""
import re
import difflib
from collections import defaultdict
import psycopg2
import numpy as np
import pandas as pd

DB = dict(host="localhost", port=5432, dbname="geo_health", user="postgres", password=os.environ["PGPASSWORD"])
RAW = str(RESTRICTED_ROOT) + "/raw/key_specialty"
BASE = str(PROJECT_ROOT) + ""
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
PAT = {
    "cardiology": r"心血管内科|心内科|心血管科|心脏内科|心内",
    "neurology": r"神经内科|神内|脑病科",
    "neurosurgery": r"神经外科|神外|脑外科",
    "critical_care_medicine": r"重症医学科|重症监护|ICU|RICU|CCU|危重症",
    "trauma_orthopedics": r"骨科|骨外科|创伤骨科|骨伤科|关节外科|脊柱外科|创伤外科|骨泌科|骨关节",
    "emergency_medicine": r"急诊医学科|急诊科|急诊|紧急救援|急救",
}
W_L0 = {"三级": 0.8, "二级": 0.5, "一级": 0.3}
# v7 用户裁决：建设与确认同权
W_L1 = {("national", False): 1.4, ("provincial", False): 1.2,
        ("national", True): 1.4, ("provincial", True): 1.2}
TYPE_SP = {"骨科医院": "trauma_orthopedics", "骨伤医院": "trauma_orthopedics",
           "心血管病医院": "cardiology", "儿童医院": "emergency_medicine"}
NOT_COUNTED_TYPES = {"妇幼保健院", "中医医院", "儿童医院"}


def clean(s):
    if not isinstance(s, str):
        return ""
    s = s.strip().replace("（", "(").replace("）", ")")
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[\s·•\-—]+", "", s)


def norm_admin(s):
    if not isinstance(s, str):
        return ""
    s = s.strip()
    return re.sub(r"(特别行政区|壮族自治区|回族自治区|维吾尔自治区|自治区|省|市|地区|盟|自治州|县|区|旗)$", "", s)


def bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


c = psycopg2.connect(**DB)
ros = pd.read_sql("select src_seq, province_std, city_raw, district_raw, hospital_name, hospital_alias, "
                  "level_norm, hospital_type_raw, beds_num, departments, intro, intro_masked, address "
                  "from health_stats.hospital_roster_2024", c)
poi = pd.read_sql("select id, name, province, city, district, lng_wgs84, lat_wgs84 from poi.hospital_poi", c)
cnty = pd.read_sql('select "区划码"::text as county_code, "县级" as county, "地级" as city, "省级" as province, '
                   'ST_X(ST_Centroid(geom)) as cx, ST_Y(ST_Centroid(geom)) as cy '
                   'from accessibility.shp_acc_county', c)
c.close()
print("loaded roster", len(ros), "poi", len(poi), "county", len(cnty), flush=True)

# ---------- 1. 科室证据 ----------
ros["dep"] = ros["departments"].fillna("")
ros["intro"] = ros["intro"].fillna("").str.replace("暂无医院简介", "", regex=False)
ros["k"] = ros["hospital_name"].map(clean)
ros["ka"] = ros["hospital_alias"].map(clean)
ros["is_general"] = ros["hospital_type_raw"].eq("综合医院")
ros["dept_field_available"] = ros["dep"].str.len() > 0
for sp, p in PAT.items():
    rx = re.compile(p)
    dm = ros["dep"].apply(lambda s: bool(rx.search(s)))
    im = ros["intro"].apply(lambda s: bool(rx.search(s)))
    ros["ev_" + sp] = dm | im
    ros["src_" + sp] = ["departments+intro" if a and b else ("departments" if a else ("intro" if b else "none"))
                        for a, b in zip(dm, im)]
ros["not_counted"] = ros["hospital_type_raw"].isin(NOT_COUNTED_TYPES) | ros["hospital_name"].fillna("").str.contains("中医院|中医学院附属")
ros["is_clinic"] = ros["hospital_type_raw"].isin(["门诊"])

# ---------- 2. POI 五级高置信匹配 ----------
poi["k"] = poi["name"].map(clean)
poi = poi[poi["k"].str.len() >= 3].reset_index(drop=True)
# 去重：同名同坐标只留一条
poi["_rl"] = poi["lng_wgs84"].round(4).astype(str) + "," + poi["lat_wgs84"].round(4).astype(str)
poi = poi.drop_duplicates(subset=["k", "_rl"]).reset_index(drop=True)
idx_p = defaultdict(list)
idx_cd = defaultdict(list)
idx_pc = defaultdict(list)
for i, (p, ct, dt, k) in enumerate(zip(poi["province"], poi["city"], poi["district"], poi["k"])):
    if k:
        idx_p[(p, k)].append(i)
        idx_cd[(p, ct, dt)].append(i)
        idx_pc[(p, ct)].append(i)

# 池内 bigram 索引（相似度预筛）
pool_bg = {}
def get_pool(key):
    if key not in pool_bg:
        pool_bg[key] = [(i, bigrams(poi.at[i, "k"])) for i in key]
    return pool_bg[key]

ros["poi_id"] = pd.NA
ros["lng"] = pd.NA
ros["lat"] = pd.NA
ros["geo_confidence"] = "unmatched"
ros["county_code"] = ""
stat = defaultdict(int)

ADMIN_TOKENS = lambda r: [x for x in [r["province_std"], r["city_raw"], r["district_raw"]] if isinstance(x, str) and len(x) >= 2]

for idx, r in ros.iterrows():
    k, ka, p, ct, dt = r["k"], r["ka"], r["province_std"], r["city_raw"], r["district_raw"]
    hit = None
    conf = "unmatched"
    # 2.1 精确名 / 别名
    for key, tag in ((k, "poi_exact"), (ka, "poi_exact_alias")):
        if not key or hit is not None:
            continue
        ex = idx_p.get((p, key), [])
        if ex:
            same = [i for i in ex if poi.at[i, "city"] == ct and (not dt or poi.at[i, "district"] == dt)]
            if len(same) == 1:
                hit, conf = same[0], tag
            elif len(ex) == 1:
                hit, conf = ex[0], tag + "_prov_unique"
    # 区县池（缺失时用市级池）
    pool_key = (p, ct, dt)
    pool = idx_cd.get(pool_key, [])
    if not pool and dt and not dt.endswith(("县", "区", "市", "旗")):
        pool = idx_cd.get((p, ct, dt + "县"), []) + idx_cd.get((p, ct, dt + "区"), [])
    pool_scope = "cd"
    if not pool:
        pool = idx_pc.get((p, ct), [])
        pool_scope = "city"
    if hit is None and pool:
        # 2.2 双向包含（短名>=4，唯一/最长唯一）
        cand = [i for i in pool if 4 <= min(len(poi.at[i, "k"]), len(k))
                and (k.endswith(poi.at[i, "k"]) or poi.at[i, "k"].endswith(k))]
        if cand:
            mx = max(len(poi.at[i, "k"]) for i in cand)
            top = [i for i in cand if len(poi.at[i, "k"]) == mx]
            if len(top) == 1:
                hit, conf = top[0], f"poi_contains_{pool_scope}"
        # 2.3 剥前缀精确唯一
        if hit is None:
            variants = set()
            for tok in sorted(ADMIN_TOKENS(r), key=len, reverse=True):
                kk = k
                for t2 in (tok, norm_admin(tok)):
                    if t2 and kk.startswith(t2) and len(kk) - len(t2) >= 4:
                        kk = kk[len(t2):]
                if kk != k:
                    variants.add(kk)
            for v in variants:
                m = [i for i in pool if poi.at[i, "k"] == v]
                if len(m) == 1:
                    hit, conf = m[0], f"poi_stripped_{pool_scope}"
                    break
        # 2.4 difflib 相似度（bigram 预筛 -> SequenceMatcher）
        if hit is None and len(k) >= 5:
            bg = bigrams(k)
            scored = []
            for i in pool:
                pk = poi.at[i, "k"]
                if abs(len(pk) - len(k)) > 4:
                    continue
                pb = bigrams(pk)
                j = len(bg & pb) / max(1, len(bg | pb))
                if j >= 0.45:
                    scored.append((j, i))
            if scored:
                scored.sort(reverse=True)
                best = []
                for _, i in scored[:15]:
                    ratio = difflib.SequenceMatcher(None, k, poi.at[i, "k"]).ratio()
                    best.append((ratio, i))
                best.sort(reverse=True)
                if best and best[0][0] >= 0.85 and (len(best) == 1 or best[1][0] < 0.75):
                    hit, conf = best[0][1], f"poi_sim_{pool_scope}"
    if hit is not None:
        ros.at[idx, "poi_id"] = poi.at[hit, "id"]
        ros.at[idx, "lng"] = poi.at[hit, "lng_wgs84"]
        ros.at[idx, "lat"] = poi.at[hit, "lat_wgs84"]
        ros.at[idx, "geo_confidence"] = conf
        stat[conf] += 1

print("POI matched:", (ros["geo_confidence"].str.startswith("poi_")).sum(), flush=True)
for kk, vv in sorted(stat.items()):
    print("  ", kk, vv, flush=True)

# ---------- 3. 县级质心兜底 ----------
cnty["p"] = cnty["province"].map(norm_admin)
cnty["c"] = cnty["city"].map(norm_admin)
cnty["d"] = cnty["county"].map(norm_admin)
idx_pcd, idx_pd, idx_d = defaultdict(list), defaultdict(list), defaultdict(list)
for i, (p, ct, d) in enumerate(zip(cnty["p"], cnty["c"], cnty["d"])):
    idx_pcd[(p, ct, d)].append(i); idx_pd[(p, d)].append(i); idx_d[d].append(i)

for idx, r in ros.iterrows():
    if pd.notna(r["lng"]):
        continue
    p, ct, dt = norm_admin(r["province_std"]), norm_admin(r["city_raw"]), norm_admin(r["district_raw"])
    ci = None
    if idx_pcd.get((p, ct, dt)):
        ci = idx_pcd[(p, ct, dt)][0]; conf = "county_centroid"
    elif idx_pd.get((p, dt)):
        ci = idx_pd[(p, dt)][0]; conf = "county_centroid"
    elif len(idx_d.get(dt, [])) == 1:
        ci = idx_d[dt][0]; conf = "county_centroid_weak"
    if ci is not None:
        ros.at[idx, "lng"] = cnty.at[ci, "cx"]
        ros.at[idx, "lat"] = cnty.at[ci, "cy"]
        ros.at[idx, "geo_confidence"] = conf
        ros.at[idx, "county_code"] = cnty.at[ci, "county_code"]
print("geo located:", ros["lng"].notna().sum(), "/", len(ros), flush=True)

# ---------- 3b. 跨省错配与非大陆记录清洗（v7b, 2026-12-30） ----------
# 审计发现：名册源数据行政区划字段脏，质心兜底把 560 家医院错挂到异省县
# （如大连普兰店市医院 → 西藏普兰县 542521），造成 Map2 边界虚假高值块。
PCODE = {"11": "北京市", "12": "天津市", "13": "河北省", "14": "山西省", "15": "内蒙古自治区",
         "21": "辽宁省", "22": "吉林省", "23": "黑龙江省", "31": "上海市", "32": "江苏省",
         "33": "浙江省", "34": "安徽省", "35": "福建省", "36": "江西省", "37": "山东省",
         "41": "河南省", "42": "湖北省", "43": "湖南省", "44": "广东省", "45": "广西壮族自治区",
         "46": "海南省", "50": "重庆市", "51": "四川省", "52": "贵州省", "53": "云南省",
         "54": "西藏自治区", "61": "陕西省", "62": "甘肃省", "63": "青海省",
         "64": "宁夏回族自治区", "65": "新疆维吾尔自治区"}
cc_prov = ros["county_code"].str[:2].map(PCODE)
bad = (ros["county_code"] != "") & cc_prov.notna() & (cc_prov != ros["province_std"])
print("cross-province misassigned, geo dropped:", int(bad.sum()), flush=True)
ros.loc[bad, "lng"] = np.nan; ros.loc[bad, "lat"] = np.nan
ros.loc[bad, "geo_confidence"] = "dropped_misassign"
ros.loc[bad, "county_code"] = ""
NON_MAINLAND = ["中国台湾", "中国香港", "中国澳门"]
nm = ros["province_std"].isin(NON_MAINLAND)
print("non-mainland records, geo dropped:", int(nm.sum()), flush=True)
ros.loc[nm, "lng"] = np.nan; ros.loc[nm, "lat"] = np.nan
ros.loc[nm, "geo_confidence"] = "dropped_nonmainland"
ros.loc[nm, "county_code"] = ""

# ---------- 3c. 名称-地名反向校验纠正（v7c, 2026-12-30） ----------
# §3b 漏网情形：源数据 province_std 与 county_code 一致地错（如普兰店市医院省份字段=西藏）。
# 经 audit_name_mismatch.py（3字+地名词）与 audit_within_province.py（省内3字+）
# 扫描并逐条人工复核，共 20 条真错挂；重挂真实县并改用该县质心坐标。
FIX3C = {
    # 跨省 17 条
    41693: ("辽宁省", "210214"), 41694: ("辽宁省", "210214"), 41695: ("辽宁省", "210214"),
    41696: ("辽宁省", "210214"), 41697: ("辽宁省", "210214"),          # 普兰店×5（大连）
    32899: ("新疆维吾尔自治区", "650422"), 32900: ("新疆维吾尔自治区", "650422"),  # 托克逊×2（边界表新码）
    32920: ("青海省", "632801"),                                          # 格尔木铁路医院
    33568: ("内蒙古自治区", "152201"), 33569: ("内蒙古自治区", "152201"),
    33570: ("内蒙古自治区", "152201"), 33571: ("内蒙古自治区", "152201"),  # 乌兰浩特×4
    10290: ("内蒙古自治区", "150124"), 10291: ("内蒙古自治区", "150124"),
    10292: ("内蒙古自治区", "150124"),                                    # 清水河县×3
    19192: ("江苏省", "320812"),                                          # 淮安清江浦
    19947: ("辽宁省", "210423"),                                          # 清原大孤家
    # 省内 3 条
    23339: ("湖北省", "420682"),                                          # 老河口赞阳（原挂武汉江汉区）
    42028: ("新疆维吾尔自治区", "654324"),                                # 哈巴河县人民医院（原挂阿勒泰市）
    42411: ("新疆维吾尔自治区", "650203"),                                # 克拉玛依市中心医院（原挂阿克陶县）
}
cnty_c = cnty.set_index("county_code")
fixed3c = 0
for seq, (prov, ccode) in FIX3C.items():
    m = ros["src_seq"] == seq
    if not m.any():
        print("  !! FIX3C src_seq not found:", seq, flush=True)
        continue
    ros.loc[m, "province_std"] = prov
    ros.loc[m, "county_code"] = ccode
    ros.loc[m, "lng"] = cnty_c.at[ccode, "cx"]
    ros.loc[m, "lat"] = cnty_c.at[ccode, "cy"]
    ros.loc[m, "geo_confidence"] = "county_centroid_corrected"
    fixed3c += int(m.sum())
print("name-toponym reverse-check corrected:", fixed3c, flush=True)

# ---------- 4. 重点专科标记（v9，仅国家/省级，排除 not_counted） ----------
ks = pd.read_csv(f"{RAW}/key_specialty_all_v10.csv", encoding="utf-8-sig", dtype=str).fillna("")
ks = ks[(ks["tier"].isin(["national", "provincial"])) & (ks["in_scope"].isin(SPS)) &
        (ks["not_counted_flag"] != "True")]
ks["is_build"] = ks["is_build_project"].astype(str).str.lower().eq("true")
ks["k"] = ks["hospital"].map(clean)
ks_map = defaultdict(list)
for _, r in ks.iterrows():
    if r["k"]:
        ks_map[(r["province"], r["k"])].append(r)
PROV_SHORT = {"北京": "北京市", "天津": "天津市", "上海": "上海市", "重庆": "重庆市"}
ros["prov_short"] = ros["province_std"].str.replace(r"(省|市|自治区|壮族自治区|回族自治区|维吾尔自治区)$", "", regex=True)

ks_hit = defaultdict(list)
for (prov, k), rows in ks_map.items():
    cand = ros[(ros["prov_short"] == prov) & (ros["k"] == k)]
    if cand.empty:
        cand = ros[(ros["prov_short"] == prov) & (ros["k"].str.endswith(k, na=False)) & (ros["k"].str.len() - len(k) <= 6)]
    if len(cand) > 3:
        cand = cand[cand["level_norm"].isin(["三级", "二级"])]
    # v10：名册同名同省重复记录（如太钢总医院×2、大同三院×2）只挂一条，防供给重复计
    if len(cand) > 1:
        GRE = {"poi_exact": 0, "poi_exact_prov_unique": 1, "poi_exact_alias": 2,
               "poi_exact_alias_prov_unique": 3, "ks_match_v4": 4, "poi_contains_cd": 5,
               "poi_contains_city": 6, "poi_sim_cd": 7, "poi_sim_city": 8, "poi_stripped_cd": 9}
        cand = cand.assign(_gr=cand["geo_confidence"].map(lambda g: GRE.get(g, 50 if str(g).startswith("county_centroid") else 30)))
        cand = cand.sort_values("_gr").drop_duplicates("k", keep="first")
    for _, rr in cand.iterrows():
        for kr in rows:
            ks_hit[rr["src_seq"]].append((kr["in_scope"], kr["tier"], kr["is_build"]))
print("名册中命中重点专科医院:", len(ks_hit), flush=True)

# ---------- 4b. ks_match_v4 坐标补全 ----------
km = pd.read_csv(f"{BASE}/results/ks_match_v4.csv", encoding="utf-8-sig", dtype=str).fillna("")
km["k"] = km["hospital"].map(clean)
km_coord = km.drop_duplicates("hospital").set_index("hospital")[["lng", "lat", "province"]]
coord_fix = 0
for _, kr in km.iterrows():
    cand = ros[(ros["prov_short"] == kr["province"]) & (ros["k"] == kr["k"])]
    if len(cand) > 1:
        cand = cand[cand["level_norm"].isin(["三级", "二级"])]
    for _, rr in cand.iterrows():
        if pd.isna(ros.at[rr.name, "lng"]):
            ros.at[rr.name, "lng"] = float(kr["lng"])
            ros.at[rr.name, "lat"] = float(kr["lat"])
            ros.at[rr.name, "geo_confidence"] = "ks_match_v4_coord"
            coord_fix += 1
print("ks_match_v4 坐标补全:", coord_fix, flush=True)

# ---------- 5. 生成两张派生表 ----------
prof_rows = []
spec_rows = []
for _, r in ros.iterrows():
    seq = int(r["src_seq"])
    lv = r["level_norm"]
    w0 = W_L0.get(lv, 0.0)
    hits = ks_hit.get(seq, [])
    flag_nc = bool(r["not_counted"])
    is_g = bool(r["is_general"])
    is_cl = bool(r["is_clinic"])
    trow = r["hospital_type_raw"]
    geo = r["geo_confidence"]
    has_geo = pd.notna(r["lng"]) and pd.notna(r["lat"])
    ks_tiers = sorted(set(h[1] for h in hits))
    ks_status = "confirmed" if any(not h[2] for h in hits) else ("build" if hits else "none")
    prof_rows.append({
        "src_seq": seq, "province_std": r["province_std"], "city_raw": r["city_raw"],
        "district_raw": r["district_raw"], "hospital_name": r["hospital_name"],
        "level_norm": lv, "hospital_type_raw": trow, "is_general": is_g,
        "beds_num": int(r["beds_num"]) if pd.notna(r["beds_num"]) else None,
        "dept_field_available": bool(r["dept_field_available"]),
        "not_counted_flag": flag_nc, "is_clinic": is_cl,
        "w_general": w0 if (not flag_nc and not is_cl) else 0.0,
        "ks_tier_max": "|".join(ks_tiers), "ks_status": ks_status,
        "ks_n_specialties": len(set(h[0] for h in hits)),
        "poi_id": int(r["poi_id"]) if pd.notna(r["poi_id"]) else None,
        "lng": float(r["lng"]) if pd.notna(r["lng"]) else None,
        "lat": float(r["lat"]) if pd.notna(r["lat"]) else None,
        "geo_confidence": geo, "county_code": r.get("county_code", ""),
    })
    hit_sp = {(h[0], h[1], h[2]) for h in hits}
    for sp in SPS:
        ev = bool(r["ev_" + sp]) and not flag_nc and not is_cl
        src = r["src_" + sp] if ev else "none"
        if not is_g and trow in TYPE_SP and TYPE_SP[trow] == sp and not flag_nc and not is_cl:
            ev = True; src = "specialty_type+" + src
        sp_hits = [h for h in hit_sp if h[0] == sp]
        w1, ks_t, ks_s = 0.0, "", "none"
        if sp_hits:
            best = max(sp_hits, key=lambda h: W_L1[(h[1], h[2])])
            w1 = W_L1[(best[1], best[2])]
            ks_t, ks_s = best[1], ("build" if best[2] else "confirmed")
        w_final = max(w0, w1) if (ev or w1 > 0) and not flag_nc and not is_cl and has_geo else 0.0
        include = (w_final > 0) and ((lv in W_L0) or (w1 > 0)) and (not flag_nc) and (not is_cl) and has_geo
        reason = ("L1_" + ks_t + "_" + ks_s if w1 > w0 else ("L0_" + lv + "_ev" if ev else
                  ("L1_" + ks_t + "_no_dept_ev" if w1 > 0 else "excluded")))
        spec_rows.append({
            "src_seq": seq, "province_std": r["province_std"], "hospital_name": r["hospital_name"],
            "specialty": sp, "level_norm": lv, "hospital_type_raw": trow,
            "evidence_flag": ev, "evidence_source": src,
            "ks_tier": ks_t, "ks_status": ks_s,
            "w_general": w0 if not flag_nc and not is_cl else 0.0,
            "w_critical": w1, "w_final": w_final if include else 0.0,
            "included_main": include, "include_reason": reason,
            "not_counted_flag": flag_nc, "geo_confidence": geo,
            "lng": r["lng"], "lat": r["lat"],
        })

# ---------- 5b. 追加名册外重点专科医院 ----------
matched_names = set(ros[ros["src_seq"].isin(ks_hit.keys())]["k"])
extra_h = {}
for _, kr in ks.iterrows():
    if kr["k"] in matched_names or kr["hospital"] not in km_coord.index:
        continue
    extra_h.setdefault(kr["hospital"], []).append((kr["in_scope"], kr["tier"], kr["is_build"], kr["province"]))
extra_n = 0
for hname, hrows in extra_h.items():
    seq = -1000 - extra_n
    extra_n += 1
    cc = km_coord.loc[hname]
    prov = hrows[0][3]
    prof_rows.append({
        "src_seq": seq, "province_std": prov, "city_raw": "", "district_raw": "",
        "hospital_name": hname, "level_norm": "未评级", "hospital_type_raw": "重点专科名单医院",
        "is_general": False, "beds_num": None, "dept_field_available": False,
        "not_counted_flag": False, "is_clinic": False, "w_general": 0.0,
        "ks_tier_max": "|".join(sorted(set(h[1] for h in hrows))),
        "ks_status": "confirmed" if any(not h[2] for h in hrows) else "build",
        "ks_n_specialties": len(set(h[0] for h in hrows)),
        "poi_id": None, "lng": float(cc["lng"]), "lat": float(cc["lat"]),
        "geo_confidence": "ks_match_v4", "county_code": "",
    })
    hit_sp = {(h[0], h[1], h[2]) for h in hrows}
    for sp in SPS:
        sp_hits = [h for h in hit_sp if h[0] == sp]
        w1, ks_t, ks_s = 0.0, "", "none"
        if sp_hits:
            best = max(sp_hits, key=lambda h: W_L1[(h[1], h[2])])
            w1 = W_L1[(best[1], best[2])]
            ks_t, ks_s = best[1], ("build" if best[2] else "confirmed")
        spec_rows.append({
            "src_seq": seq, "province_std": prov, "hospital_name": hname,
            "specialty": sp, "level_norm": "未评级", "hospital_type_raw": "重点专科名单医院",
            "evidence_flag": False, "evidence_source": "none",
            "ks_tier": ks_t, "ks_status": ks_s,
            "w_general": 0.0, "w_critical": w1, "w_final": w1 if w1 > 0 else 0.0,
            "included_main": w1 > 0, "include_reason": ("L1_" + ks_t + "_" + ks_s if w1 > 0 else "excluded"),
            "not_counted_flag": False, "geo_confidence": "ks_match_v4",
            "lng": float(cc["lng"]), "lat": float(cc["lat"]),
        })
print("追加名册外重点专科医院:", extra_n, flush=True)

prof = pd.DataFrame(prof_rows)
spec = pd.DataFrame(spec_rows)
for col in ["src_seq", "beds_num", "poi_id"]:
    prof[col] = prof[col].astype("Int64")
spec["src_seq"] = spec["src_seq"].astype("Int64")
print("profile rows", len(prof), "specialty rows", len(spec), flush=True)
print("main included (hospital x specialty):", int(spec["included_main"].sum()), flush=True)
print(spec[spec["included_main"]]["include_reason"].value_counts().to_string(), flush=True)
print("\n按专科纳入医院数:")
print(spec[spec["included_main"]].groupby("specialty")["src_seq"].nunique().to_string(), flush=True)
print("\n主纳入医院定位置信度分布:")
inc = spec[spec["included_main"]].drop_duplicates(["src_seq"])
print(inc["geo_confidence"].value_counts().to_string(), flush=True)

# ---------- 6. 写入 PostgreSQL ----------
c = psycopg2.connect(**DB)
cur = c.cursor()
cur.execute("DROP TABLE IF EXISTS health_stats.hospital_emergency_specialty_v7")
cur.execute("DROP TABLE IF EXISTS health_stats.hospital_emergency_profile_v7")
cur.execute("""CREATE TABLE health_stats.hospital_emergency_profile_v7 (
    src_seq integer PRIMARY KEY,
    province_std text, city_raw text, district_raw text, hospital_name text,
    level_norm text, hospital_type_raw text, is_general boolean,
    beds_num integer, dept_field_available boolean, not_counted_flag boolean, is_clinic boolean,
    w_general double precision, ks_tier_max text, ks_status text, ks_n_specialties integer,
    poi_id bigint, lng double precision, lat double precision, geo_confidence text, county_code text
)""")
cur.execute("""CREATE TABLE health_stats.hospital_emergency_specialty_v7 (
    src_seq integer, province_std text, hospital_name text, specialty text,
    level_norm text, hospital_type_raw text, evidence_flag boolean, evidence_source text,
    ks_tier text, ks_status text, w_general double precision, w_critical double precision,
    w_final double precision, included_main boolean, include_reason text,
    not_counted_flag boolean, geo_confidence text, lng double precision, lat double precision,
    PRIMARY KEY (src_seq, specialty)
)""")
c.commit()
cur.execute("SET search_path TO health_stats, public")
from io import StringIO
for df, table in [(prof, "hospital_emergency_profile_v7"),
                  (spec, "hospital_emergency_specialty_v7")]:
    buf = StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    cur.copy_from(buf, table, sep=",", null="")
c.commit()
c.close()
print("SAVED to health_stats.hospital_emergency_profile_v7 / hospital_emergency_specialty_v7", flush=True)
