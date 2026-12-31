import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""s7_provincial_v7.py — v7 分省统计表 + 三面板顶刊图
输出:
  results/Table7_provincial_v7.csv/.md
  results/figures/Fig7_provincial_v7.{png,pdf}
    Panel A: 31省分型人口份额堆叠（按缺口份额降序，†标注名单不完整省份）
    Panel B: A_general vs A_crit 哑铃图 + 缺口人口
    Panel C: 管理象限（一般急救底座 x 危重增量覆盖 → 四类干预策略）
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PROJ = str(PROJECT_ROOT) + ""
FIGDIR = f"{PROJ}/results/figures"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df = pd.read_csv(f"{PROJ}/results/county_capability_v7.csv",
                 encoding="utf-8-sig", dtype={"county_code": str})
df = df[df["province"].notna()].copy()
# 剔除无可达性数据/不参与统计的省级单元（不统计、港澳，typology 全空）
df = df[~df["province"].isin(["不统计", "澳门特别行政区", "香港特别行政区", "台湾省"])].copy()
df = df[df["typology"].notna()].copy()
for c in ["pop", "A_general", "A_crit"]:
    df[c] = df[c].astype(float)

TYPES = ["dual_covered", "general_covered_critical_beyond", "dual_beyond", "critical_only"]
TYPE_COLORS = {
    "dual_covered": "#2166ac",
    "general_covered_critical_beyond": "#fdae61",
    "dual_beyond": "#b2182b",
    "critical_only": "#92c5de",
}
TYPE_LABELS = {
    "dual_covered": "General + critical uplift",
    "general_covered_critical_beyond": "General covered, no critical uplift",
    "dual_beyond": "Beyond both",
    "critical_only": "Critical uplift only",
}
GAP_TYPES = ["general_covered_critical_beyond", "dual_beyond"]

# 名单完整性风险省份（审计 10.1/15.2：官方全表未获或建设项目库部分覆盖）
DATA_FLAG = {"浙江省", "河北省", "四川省", "广东省"}  # 山西 2023/2024/2025 三批已补齐，移出

rows = []
for prov, sub in df.groupby("province"):
    pop = sub["pop"].sum()
    r = {"province": prov, "n_counties": len(sub), "pop_total": pop,
         "A_general_pw": float((sub["A_general"] * sub["pop"]).sum() / pop),
         "A_crit_pw": float((sub["A_crit"] * sub["pop"]).sum() / pop)}
    for t in TYPES:
        s = sub[sub["typology"] == t]
        r[f"popshare_{t}"] = float(s["pop"].sum() / pop)
    r["pop_gap"] = float(sub.loc[sub["typology"].isin(GAP_TYPES), "pop"].sum())
    r["popshare_gap"] = r["pop_gap"] / pop
    r["uplift_share"] = float(sub.loc[sub["typology"].isin(
        ["dual_covered", "critical_only"]), "pop"].sum() / pop)
    r["data_flag"] = "incomplete_roster" if prov in DATA_FLAG else ""
    rows.append(r)

T7 = pd.DataFrame(rows).sort_values("popshare_gap", ascending=False).reset_index(drop=True)
T7.insert(0, "rank", T7.index + 1)
T7.to_csv(f"{PROJ}/results/Table7_provincial_v7.csv", index=False, encoding="utf-8-sig")

PROV_EN = {
    "北京市": "Beijing", "天津市": "Tianjin", "河北省": "Hebei", "山西省": "Shanxi",
    "内蒙古自治区": "Inner Mongolia", "辽宁省": "Liaoning", "吉林省": "Jilin",
    "黑龙江省": "Heilongjiang", "上海市": "Shanghai", "江苏省": "Jiangsu",
    "浙江省": "Zhejiang", "安徽省": "Anhui", "福建省": "Fujian", "江西省": "Jiangxi",
    "山东省": "Shandong", "河南省": "Henan", "湖北省": "Hubei", "湖南省": "Hunan",
    "广东省": "Guangdong", "广西壮族自治区": "Guangxi", "海南省": "Hainan",
    "重庆市": "Chongqing", "四川省": "Sichuan", "贵州省": "Guizhou", "云南省": "Yunnan",
    "西藏自治区": "Tibet", "陕西省": "Shaanxi", "甘肃省": "Gansu", "青海省": "Qinghai",
    "宁夏回族自治区": "Ningxia", "新疆维吾尔自治区": "Xinjiang",
}
T7["province_en"] = T7["province"].map(PROV_EN).fillna(T7["province"])
T7["label"] = T7.apply(lambda r: r["province_en"] + (" †" if r["data_flag"] else ""), axis=1)

# Markdown 表
md = T7.copy()
md["pop_total_M"] = (md["pop_total"] / 1e6).round(1)
md["pop_gap_M"] = (md["pop_gap"] / 1e6).round(1)
md["A_general_pw"] = (md["A_general_pw"] * 1e7).round(2)
md["A_crit_pw"] = (md["A_crit_pw"] * 1e7).round(2)
for t in TYPES:
    md[f"popshare_{t}"] = (md[f"popshare_{t}"] * 100).round(1)
md["flag"] = md["data_flag"].map({"incomplete_roster": "†", "": ""})
md = md[["rank", "label", "n_counties", "pop_total_M", "A_general_pw", "A_crit_pw",
         "popshare_dual_covered", "popshare_general_covered_critical_beyond",
         "popshare_dual_beyond", "popshare_critical_only", "pop_gap_M"]]
md.columns = ["Rank", "Province", "Counties (n)", "Pop. (M)",
              "A_general (×10⁻⁷)", "A_crit (×10⁻⁷)",
              "Gen + crit uplift (%)", "Gen covered, no crit uplift (%)",
              "Beyond both (%)", "Crit uplift only (%)", "Gap pop. (M)"]
with open(f"{PROJ}/results/Table7_provincial_v7.md", "w", encoding="utf-8") as f:
    f.write("**Table 7. Province-level summary of general vs critical-care accessibility "
            "and county typology (population-weighted, v7 equal-weight roster).**\n\n")
    f.write(md.to_markdown(index=False))
    f.write("\n\n† Provincial key-specialty roster incomplete (official full lists not publicly "
            "available at audit cutoff); gap shares for these provinces are likely overstated "
            "and should be interpreted as upper bounds.\n")
print(T7[["rank", "label", "popshare_gap", "pop_gap"]].head(8).to_string())

# ========== Fig7 三面板 ==========
plot = T7.iloc[::-1].reset_index(drop=True)
y = np.arange(len(plot))

fig = plt.figure(figsize=(15.5, 10.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.95, 1.05], wspace=0.24,
                      left=0.085, right=0.985, top=0.94, bottom=0.135)
axA = fig.add_subplot(gs[0])
axB = fig.add_subplot(gs[1], sharey=axA)
axC = fig.add_subplot(gs[2])

# --- Panel A ---
left = np.zeros(len(plot))
for t in TYPES:
    v = plot[f"popshare_{t}"].values * 100
    axA.barh(y, v, left=left, height=0.72, color=TYPE_COLORS[t],
             edgecolor="white", linewidth=0.3)
    left += v
axA.set_yticks(y)
axA.set_yticklabels(plot["label"], fontsize=7.2)
axA.set_xlim(0, 100)
axA.set_xlabel("Share of provincial population (%)    († roster incomplete: gap share = upper bound)",
               fontsize=8)
axA.set_title("A  Population shares by county typology", fontsize=9.5, loc="left", pad=6)
axA.spines[["top", "right"]].set_visible(False)
axA.tick_params(length=0)
handles = [Patch(facecolor=TYPE_COLORS[t], label=TYPE_LABELS[t]) for t in TYPES]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.085, 0.008),
           ncol=4, frameon=False, fontsize=7.2, handlelength=1.2, columnspacing=1.1)

# --- Panel B ---
xb = plot["A_general_pw"].values * 1e7
xc = plot["A_crit_pw"].values * 1e7
for yi, a, b in zip(y, xb, xc):
    axB.plot([a, b], [yi, yi], color="#d9d9d9", linewidth=0.8, zorder=1)
axB.scatter(xb, y, s=14, color="#636363", zorder=3, label="$A_{general}$ (general care)")
axB.scatter(xc, y, s=24, color="#08519c", marker="D", zorder=4,
            label="$A_{crit}$ (critical care)")
xmax = max(xb.max(), xc.max())
axB.set_xlim(0, xmax * 1.28)
axB.set_xlabel("Population-weighted accessibility ($\\times 10^{-7}$)", fontsize=8.5)
axB.set_title("B  Weighted accessibility & gap population", fontsize=9.5, loc="left", pad=6)
axB.spines[["top", "right", "left"]].set_visible(False)
axB.tick_params(length=0, labelleft=False)
axB.legend(loc="lower right", bbox_to_anchor=(1.0, -0.115), frameon=False, fontsize=7.2)
for yi, gapv in zip(y, plot["pop_gap"].values):
    axB.text(xmax * 1.05, yi, f"{gapv / 1e6:.1f}", fontsize=6.3,
             va="center", color="#b2182b")
axB.text(xmax * 1.05, len(plot) - 0.2, "Gap pop. (M)", fontsize=6.8,
         va="bottom", color="#b2182b", fontweight="bold")

# --- Panel C 管理象限 ---
qx = T7["A_general_pw"].values * 1e7
qy = T7["uplift_share"].values * 100
x_split = float(np.average(T7["A_general_pw"] * 1e7, weights=T7["pop_total"]))
y_split = float(np.average(T7["uplift_share"] * 100, weights=T7["pop_total"]))
axC.axvline(x_split, color="#969696", linewidth=0.9, linestyle="--", zorder=1)
axC.axhline(y_split, color="#969696", linewidth=0.9, linestyle="--", zorder=1)

# 选择性标注：† 省份 + 极值省份，避免顶部簇重叠
LABEL_PROV = {"北京市", "上海市", "湖北省", "西藏自治区", "内蒙古自治区",
              "新疆维吾尔自治区", "青海省", "浙江省", "山西省", "河北省",
              "四川省", "广东省", "吉林省", "云南省"}
# 手工标签偏移（points），避开拥挤簇
LABEL_OFF = {
    "北京市": (5, -2), "上海市": (-6, -6), "湖北省": (5, -6), "西藏自治区": (9, 3),
    "内蒙古自治区": (6, -2), "新疆维吾尔自治区": (6, 0), "青海省": (-6, 0),
    "浙江省": (6, -2), "山西省": (7, -3), "河北省": (7, -4), "四川省": (-7, 3),
    "广东省": (7, -11), "吉林省": (6, 0), "云南省": (6, -4),
}
for _, r in T7.iterrows():
    xv = r["A_general_pw"] * 1e7
    yv = r["uplift_share"] * 100
    face = "none" if r["data_flag"] else "#08519c"
    edge = "#b2182b" if r["data_flag"] else "#08519c"
    axC.scatter(xv, yv, s=42, facecolor=face, edgecolor=edge, linewidth=1.3, zorder=3)
    if r["province"] in LABEL_PROV:
        dx_, dy_ = LABEL_OFF.get(r["province"], (5, 1))
        axC.annotate(r["province_en"] + (" †" if r["data_flag"] else ""),
                     (xv, yv), xytext=(dx_, dy_), textcoords="offset points",
                     fontsize=6.6, color="#252525", ha="left" if dx_ > 0 else "right",
                     va="center", zorder=4)
xm = qx.max() * 1.12
axC.set_xlim(0, xm)
axC.set_ylim(-2, 108)
axC.set_xlabel("$A_{general}$ — general emergency base ($\\times 10^{-7}$)", fontsize=8.5)
axC.set_ylabel("Population with critical uplift (%)", fontsize=8.5)
axC.set_title("C  Management quadrants for intervention", fontsize=9.5, loc="left", pad=6)
axC.spines[["top", "right"]].set_visible(False)
_bbox = dict(boxstyle="round,pad=0.28", facecolor="white", alpha=0.85, edgecolor="none")
axC.text(xm * 0.99, 105, "Consolidate & sustain", fontsize=7.6, ha="right", va="top",
         color="#1a9850", fontweight="bold", bbox=_bbox, zorder=5)
axC.text(xm * 0.99, 6, "Referral network\n+ inter-county sharing", fontsize=7.6,
         ha="right", va="bottom", color="#636363", fontweight="bold", bbox=_bbox, zorder=5)
axC.text(xm * 0.015, 105, "Specialty uplift priority\n(county-hospital key\nspecialty cultivation)",
         fontsize=7.6, va="top", color="#d95f02", fontweight="bold", bbox=_bbox, zorder=5)
axC.text(xm * 0.015, 1, "Systemic base investment", fontsize=7.6, va="bottom",
         color="#7570b3", fontweight="bold", bbox=_bbox, zorder=5)
axC.scatter([], [], s=42, facecolor="none", edgecolor="#b2182b", linewidth=1.3,
            label="† roster incomplete")
axC.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), frameon=False, fontsize=7)

fig.savefig(f"{FIGDIR}/Fig7_provincial_v7.png", dpi=600, facecolor="white")
fig.savefig(f"{FIGDIR}/Fig7_provincial_v7.pdf", facecolor="white")
plt.close(fig)
print("saved Fig7_provincial_v7")
