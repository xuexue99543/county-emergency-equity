import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""s7_figures_v7.py — S7 图组 v7（双层框架口径，OriginPro 风格，全英文，非地图）
F1 分专科人口覆盖率 + Gini
F2 四型构成（县数 + 人口份额）
F3 不平等测度（含 critical_uplift）
F4 敏感性（口径变体 rho + 半径响应 d48/60/72）
F5 政策验证（千县工程，OR 动态重算）
F6 6 专科相关矩阵热力图
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = str(RESTRICTED_ROOT)
PROJ = f"{BASE}/2026-12-29_ijeqh-county-prehospital-capability-gap"
RES = f"{PROJ}/results"
FIG = f"{RES}/figures"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.linewidth": 1.0,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 4, "ytick.major.size": 4,
    "xtick.minor.size": 2, "ytick.minor.size": 2,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.top": True, "ytick.right": True, "legend.frameon": False,
    "figure.dpi": 150,
})

agg = pd.read_csv(f"{RES}/county_capability_v7.csv", encoding="utf-8-sig", dtype={"county_code": str})
agg = agg[agg["province"].notna()].copy()
sp = pd.read_csv(f"{RES}/per_specialty_stats_v7.csv", encoding="utf-8-sig")
ineq = pd.read_csv(f"{RES}/inequality_v7.csv", encoding="utf-8-sig")

SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
SP_LABELS = {"cardiology": "Cardiology", "neurology": "Neurology",
             "neurosurgery": "Neurosurgery", "critical_care_medicine": "Critical care",
             "trauma_orthopedics": "Trauma/Orthopedics", "emergency_medicine": "Emergency med."}
C_MAIN, C_ACCENT = "#2166ac", "#b2182b"

# ---- grid 加载工具（供 F4 半径响应） ----
cmap = pd.read_csv(f"{RES}/grid_county_map.csv")
popg = pd.read_csv(f"{BASE}/raw/worldpop_chn_2020_1km_grid.csv")[["pop"]]
grid = cmap.copy()
grid["pop"] = popg.values[grid["grid_idx"].values]
grid = grid[grid["county_code"].notna()].reset_index(drop=True)
grid["county_code"] = grid["county_code"].astype(str).str.replace(r"\.0$", "", regex=True)


def load_grid(f):
    return pd.read_csv(f"{RES}/{f}")[["A"]]["A"].values[grid["grid_idx"].values]


def county_pw(v):
    grid["_v"] = v
    return grid.groupby("county_code").apply(
        lambda d: np.average(d["_v"], weights=d["pop"]) if d["pop"].sum() > 0 else np.nan,
        include_groups=False)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ========== F1 分专科覆盖率 + Gini ==========
sp = sp.copy()
sp["label"] = sp["specialty"].map(SP_LABELS)
sp = sp.sort_values("pop_covered_share")
fig, ax = plt.subplots(figsize=(6.8, 4.2))
y = np.arange(len(sp))
ax.barh(y, sp["pop_covered_share"] * 100, height=0.62,
        color=C_MAIN, edgecolor="black", linewidth=0.6, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(sp["label"], fontsize=9)
ax.set_xlabel("Population within 60 min of emergency-capable supply (%)\n"
              "(tier-weighted general base + national/provincial key-specialty uplift)", fontsize=8.5)
ax.set_xlim(85, 101.5)
for i, (v, g_) in enumerate(zip(sp["pop_covered_share"] * 100, sp["gini"])):
    ax.text(v - 0.15, i, f"{v:.1f}%", va="center", ha="right", fontsize=8.5,
            color="white", fontweight="bold", zorder=4)
    ax.text(v + 0.15, i, f"Gini {g_:.2f}", va="center", ha="left", fontsize=8, color=C_ACCENT)
ax.set_axisbelow(True)
save(fig, "Fig1_specialty_coverage_v7")

# ========== F2 四型构成 ==========
t = agg.groupby("typology").agg(n=("county_code", "size"), pop=("pop", "sum"))
t["pop_share"] = t["pop"] / t["pop"].sum() * 100
t["n_share"] = t["n"] / t["n"].sum() * 100
order = ["dual_covered", "general_covered_critical_beyond", "dual_beyond", "critical_only"]
labels = ["General +\ncritical uplift", "General covered,\nno critical uplift",
          "Beyond\nboth", "Critical\nuplift only"]
colors = ["#2166ac", "#fdae61", "#b2182b", "#92c5de"]
t = t.reindex(order)

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8))
for ax, col, ttl in [(axes[0], "n_share", "Share of counties (%)"),
                     (axes[1], "pop_share", "Share of population (%)")]:
    ax.bar(range(4), t[col], color=colors, edgecolor="black", linewidth=0.6, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel(ttl, fontsize=9)
    ax.set_ylim(0, 95)
    for i, v in enumerate(t[col]):
        if v > 0.05:
            ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=8.5)
gap_pop_m = t.loc["general_covered_critical_beyond", "pop"] / 1e6
axes[1].annotate(f"{gap_pop_m:.0f} million", xy=(1, t["pop_share"].iloc[1] + 5),
                 ha="center", fontsize=9, color=C_ACCENT, fontweight="bold")
fig.tight_layout()
save(fig, "Fig2_typology_shares_v7")

# ========== F3 不平等测度 ==========
ineq2 = ineq.set_index("measure")
rows = [r for r in ("A_general", "A_crit", "critical_uplift",
                    "A_cardiology", "A_neurology", "A_neurosurgery",
                    "A_critical_care_medicine", "A_trauma_orthopedics",
                    "A_emergency_medicine") if r in ineq2.index]
labels3 = {"A_general": "General base (L0)", "A_crit": "Critical (L0+L1)",
           "critical_uplift": "Critical uplift (L1)",
           "A_cardiology": "Cardiology", "A_neurology": "Neurology",
           "A_neurosurgery": "Neurosurgery", "A_critical_care_medicine": "Critical care",
           "A_trauma_orthopedics": "Trauma/Ortho.", "A_emergency_medicine": "Emergency med."}
ineq2 = ineq2.loc[rows]
ineq2["label"] = [labels3[r] for r in rows]
ineq2 = ineq2.sort_values("gini")

fig, ax = plt.subplots(figsize=(6.8, 4.4))
y = np.arange(len(ineq2))
cols = [C_ACCENT if l == "Critical uplift (L1)" else
        ("#4393c3" if l == "General base (L0)" else C_MAIN) for l in ineq2["label"]]
ax.barh(y, ineq2["gini"], height=0.62, color=cols, edgecolor="black", linewidth=0.6, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(ineq2["label"], fontsize=9)
ax.set_xlabel("Population-weighted Gini coefficient", fontsize=9)
ax.set_xlim(0, 0.8)
for i, v in enumerate(ineq2["gini"]):
    ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5)
save(fig, "Fig3_gini_v7")

# ========== F4 敏感性 ==========
# 左: 口径变体与主 A_crit 的 Spearman rho（L2 已算 confonly/downw/evidencemiss；此处算 d48/d72 + 卒中认证）
ac_main = agg["A_crit"].values
variant_rows = []
for tag, pat in [("48-min catchment", "d48"), ("72-min catchment", "d72")]:
    comp = pd.DataFrame({s: county_pw(load_grid(f"grid_acc_v7_{s}_{pat}.csv")) for s in SPS}).mean(axis=1)
    comp = comp.reindex(agg.set_index("county_code").index).values
    m = ~(np.isnan(comp) | np.isnan(ac_main))
    r, _ = stats.spearmanr(comp[m], ac_main[m])
    variant_rows.append((tag, r))
    print(f"F4 {tag}: rho={r:.4f}")
# 覆盖半径响应（右面板）
cover_by_d = {}
for pat, dmin in [("d48", 48), ("d60", 60), ("d72", 72)]:
    for s in SPS:
        v = county_pw(load_grid(f"grid_acc_v7_{s}_{pat}.csv")) if pat != "d60" else \
            agg.set_index("county_code")[f"A_{s}"]
        v = pd.Series(v.values if hasattr(v, "values") else v, index=agg["county_code"])
        mm = agg[["county_code", "pop"]].copy()
        mm["v"] = v.values
        cover_by_d[(dmin, s)] = mm.loc[mm["v"] > 0, "pop"].sum() / mm["pop"].sum() * 100
# 从 L2 取口径变体 rho
l2 = pd.read_csv(f"{RES}/l2_validation_v7.csv", encoding="utf-8-sig")


def l2v(module, metric):
    m = l2[(l2["module"] == module) & (l2["metric"] == metric)]["value"]
    return float(m.iloc[0]) if len(m) else np.nan


for tag, mod, key in [("Confirmed-only uplift", "C_build_status", "confonly_vs_main_rho"),
                      ("Down-weighted builds", "C_build_status", "downw_vs_main_rho"),
                      ("Evidence-missing perturb.", "D_evidence_missing", "spearman_vs_main"),
                      ("Stroke-cert cross-source", "A_stroke_main", "spearman")]:
    v = l2v(mod, key)
    if not np.isnan(v):
        variant_rows.append((tag, v))

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9))
ax = axes[0]
vr = pd.DataFrame(variant_rows, columns=["tag", "rho"]).sort_values("rho")
ax.barh(range(len(vr)), vr["rho"], color=C_MAIN, edgecolor="black", linewidth=0.6, zorder=3)
ax.set_yticks(range(len(vr)))
ax.set_yticklabels(vr["tag"], fontsize=8)
ax.set_xlabel("Spearman $\\rho$ vs main $A_{crit}$ (county level)", fontsize=9)
ax.set_xlim(0, 1.15)
ax.axvline(0.7, color=C_ACCENT, linewidth=0.9, linestyle="--", zorder=2)
ax.text(0.705, len(vr) - 0.42, "0.70", fontsize=7.5, color=C_ACCENT, va="top", ha="left")
for i, v in enumerate(vr["rho"]):
    ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=8)
ax = axes[1]
for s in SPS:
    ax.plot([48, 60, 72], [cover_by_d[(48, s)], cover_by_d[(60, s)], cover_by_d[(72, s)]],
            marker="o", markersize=3.5, linewidth=1.2, label=SP_LABELS[s])
ax.set_xlabel("Catchment (min)", fontsize=9)
ax.set_ylabel("Population covered (%)", fontsize=9)
ax.set_xticks([48, 60, 72])
ax.legend(fontsize=6.8, ncol=2)
fig.tight_layout()
save(fig, "Fig4_sensitivity_v7")

# ========== F5 政策验证 ==========
import psycopg2
conn = psycopg2.connect(host="localhost", port=5432, dbname="geo_health",
                        user="postgres", password=os.environ["PGPASSWORD"])
cnty = pd.read_sql('select "区划码"::text as county_code, "县级" as name '
                   'from accessibility.shp_acc_county', conn)
conn.close()
qx = pd.read_csv(f"{BASE}/raw/qianxian/qianxian_hospitals.csv",
                 encoding="utf-8-sig", dtype=str)
FIX = {"祁阳县": "祁阳市", "子长县": "子长市", "偃师市": "偃师区", "沙湾县": "沙湾市",
       "双江拉祜族佤族布朗族傣族自治县人": "双江拉祜族佤族布朗族傣族自治县"}
name2code = {}
for _, r in cnty.iterrows():
    name2code.setdefault(r["name"], r["county_code"])
codes = {name2code[FIX.get(c, c)] for c in qx["county"].dropna().unique() if FIX.get(c, c) in name2code}
agg["is_qx"] = agg["county_code"].isin(codes)
ct = pd.crosstab(agg["is_qx"], agg["typology"], normalize="index") * 100
ct = ct.reindex(columns=order).fillna(0)
# OR: 千县工程县落入"危重增量缺如"的几率 vs 其他县
gap = agg["typology"] == "general_covered_critical_beyond"
a_ = int(((agg["is_qx"]) & gap).sum()); b_ = int(((agg["is_qx"]) & ~gap).sum())
c_ = int(((~agg["is_qx"]) & gap).sum()); d_ = int(((~agg["is_qx"]) & ~gap).sum())
orv = (a_ * d_) / max(b_ * c_, 1)
# logistic p 值近似（Wald）
se = np.sqrt(1 / max(a_, 1) + 1 / max(b_, 1) + 1 / max(c_, 1) + 1 / max(d_, 1))
z = np.log(max(orv, 1e-9)) / se
pv = 2 * (1 - stats.norm.cdf(abs(z)))
print(f"F5 千县工程: gap县 {a_}/{a_+b_} vs 其他 {c_}/{c_+d_}, OR={orv:.2f}, p={pv:.2e}")

fig, ax = plt.subplots(figsize=(6.8, 4.0))
x = np.arange(4)
w = 0.36
b1 = ax.bar(x - w / 2, ct.loc[False].values, w, color="#999999", edgecolor="black",
            linewidth=0.6, label="Other counties", zorder=3)
b2 = ax.bar(x + w / 2, ct.loc[True].values, w, color=C_ACCENT, edgecolor="black",
            linewidth=0.6, label='"Thousand-County" project counties', zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Share within group (%)", fontsize=9)
ax.legend(fontsize=8)
for bars in (b1, b2):
    for r in bars:
        if r.get_height() > 0.05:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8,
                    f"{r.get_height():.1f}", ha="center", fontsize=7.5)
ortxt = f"OR = {orv:.2f}, p < 0.001" if pv < 0.001 else f"OR = {orv:.2f}, p = {pv:.3f}"
ax.annotate(ortxt, xy=(0.02, 0.90), xycoords="axes fraction", fontsize=8.5, color=C_ACCENT)
fig.tight_layout()
save(fig, "Fig5_policy_validation_v7")

# ========== F6 专科相关矩阵 ==========
corr = agg[[f"A_{s}" for s in SPS]].corr(method="spearman")
corr.to_csv(f"{RES}/validation_specialty_corr_v7.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(5.6, 4.6))
short = ["Cardiol.", "Neurol.", "Neurosurg.", "Crit. care", "Trauma", "Emergency"]
cm = corr.values.copy()
np.fill_diagonal(cm, np.nan)
im = ax.imshow(cm, cmap="YlGnBu", vmin=0.3, vmax=0.9)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels(short, fontsize=8, rotation=25, ha="right")
ax.set_yticklabels(short, fontsize=8)
ax.tick_params(which="minor", top=False, right=False, bottom=False, left=False)
ax.tick_params(which="major", top=False, right=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for i in range(6):
    for j in range(6):
        if not np.isnan(cm[i, j]):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if cm[i, j] > 0.65 else "#333333")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Spearman $\\rho$", fontsize=8.5)
cbar.ax.tick_params(labelsize=8)
fig.tight_layout()
save(fig, "Fig6_specialty_corr_v7")

print("ALL v7 FIGURES DONE")
