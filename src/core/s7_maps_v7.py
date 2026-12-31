import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get('RESTRICTED_DATA_ROOT', PROJECT_ROOT / 'restricted_data'))
# -*- coding: utf-8 -*-
"""s7_maps_v7.py — v7 顶刊风格地图（GS(2024)0650 底图）
相对 v6 的升级：
  1) 色盲安全配色（ColorBrewer RdBu 派生），图例附人口/县数份额（信息密度）
  2) 主图加结论注记框（management takeaway）、比例尺、指北针
  3) Map2 改用感知均匀 YlGnBu 连续色带 + 分位数断点标注
输出: results/figures/Map1_typology_v7.{png,pdf}, Map2_Acrit_v7.{png,pdf}
"""
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, os.environ.get("PIPELINE_LIB", str(PROJECT_ROOT / "pipeline_lib")))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
import map_basemap as mb

PROJ = str(PROJECT_ROOT) + ""
FIGDIR = f"{PROJ}/results/figures"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,   # TrueType，期刊排版可编辑
    "ps.fonttype": 42,
})

agg = pd.read_csv(f"{PROJ}/results/county_capability_v7.csv",
                  encoding="utf-8-sig", dtype={"county_code": str})

admin, dash, coast = mb.load_layers("county")
admin["county_code"] = admin["gb"].astype(str).str[-6:]
g = admin.merge(agg[["county_code", "typology", "A_crit", "A_general", "pop"]],
                on="county_code", how="left")
print(f"GS counties: {len(admin)}, matched: {g['typology'].notna().sum()}")

# ---------- 主图范围 ----------
y_cut = mb.project_lonlat(110, 17.3)[1]
mainland = admin[admin.geometry.centroid.y >= y_cut]
mx0, my0, mx1, my1 = mainland.total_bounds
dx, dy = mx1 - mx0, my1 - my0
mx0, mx1 = mx0 - 0.015 * dx, mx1 + 0.015 * dx
my0, my1 = my0 - 0.02 * dy, my1 + 0.02 * dy

ix0, iy0 = mb.project_lonlat(104.5, 2.0)
ix1, iy1 = mb.project_lonlat(123.5, 24.5)
ix0, ix1 = min(ix0, ix1), max(ix0, ix1)
iy0, iy1 = min(iy0, iy1), max(iy0, iy1)

# ---------- 色盲安全配色 ----------
TYPE_COLORS = {
    "dual_covered": "#2166ac",                       # 深蓝
    "general_covered_critical_beyond": "#fdae61",    # 琥珀
    "dual_beyond": "#b2182b",                        # 深红
    "critical_only": "#92c5de",                      # 浅蓝
}
ORDER = ["dual_covered", "general_covered_critical_beyond", "dual_beyond", "critical_only"]

# 份额注记（图例信息密度，双行防裁切）
tp = agg.groupby("typology")["pop"].sum()
tc = agg["typology"].value_counts()
tot_p, tot_c = tp.sum(), len(agg)
TYPE_LABELS = {
    k: f"{lab}\n{tp.get(k, 0) / tot_p * 100:.1f}% pop., n={tc.get(k, 0)}"
    for k, lab in {
        "dual_covered": "General + critical uplift",
        "general_covered_critical_beyond": "General covered, no critical uplift",
        "dual_beyond": "Beyond both",
        "critical_only": "Critical uplift only",
    }.items()
}

prov, _, _ = mb.load_layers("province")

# 名单不完整四省（审计 10.1/15.2：河北125项/四川2026批/广东2025附件1官方全表未获，
# 浙江为建设项目库体例覆盖不全；山西 2023/2024/2025 三批已从官方附件补齐，移出）→ 斜纹叠加，标示"缺口份额=上界"
FLAGGED_PROV = ["浙江省", "河北省", "四川省", "广东省"]
flag = prov[prov["name"].isin(FLAGGED_PROV)]


def add_flag_hatch(ax, zorder=4, lw=0.0):
    """伪影省份斜纹覆盖层（主图与附图共用）"""
    flag.plot(ax=ax, facecolor="none", edgecolor="#7f7f7f",
              linewidth=lw, hatch="/////", zorder=zorder)


FLAG_HANDLE = Patch(facecolor="none", edgecolor="#7f7f7f", hatch="/////",
                    label="Provincial roster incomplete †\n(ZJ/HEB/SC/GD = upper bound)")

# 稀疏人口县（<3万）：比值型测度小分母不稳定区，点纹叠加提示（仅 Map2）
SPARSE = g[g["pop"].astype(float) < 30000]
SPARSE_HANDLE = Patch(facecolor="none", edgecolor="#525252", hatch="..",
                      label="Sparse population (<30k):\nratio instability — interpret with caution")


def add_sparse_stipple(ax, zorder=4):
    SPARSE.plot(ax=ax, facecolor="none", edgecolor="#525252",
                linewidth=0.0, hatch="..", zorder=zorder)

MAIN_RECT = [0.005, 0.005, 0.735, 0.985]
INSET_RECT = [0.755, 0.02, 0.235, 0.24]
LEGEND_XY = (0.762, 0.985)
CBAR_RECT = [0.795, 0.62, 0.020, 0.26]


def add_inset(fig, admin_gdf, value_col, colors=None, cmap=None, norm=None, prov_gdf=None):
    inset_ax = fig.add_axes(INSET_RECT)
    inset_ax.set_aspect("equal")
    inset_ax.set_xticks([]); inset_ax.set_yticks([])
    inset_ax.set_xlim(ix0, ix1); inset_ax.set_ylim(iy0, iy1)
    if prov_gdf is not None:
        prov_gdf.plot(ax=inset_ax, facecolor="#f2f2f2", edgecolor="none", zorder=0)
    if colors is not None:
        admin_gdf.plot(ax=inset_ax, facecolor=admin_gdf["_color"],
                       edgecolor="#bdbdbd", linewidth=0.05, zorder=1)
    else:
        admin_gdf.plot(ax=inset_ax, column=value_col, cmap=cmap, norm=norm,
                       edgecolor="#bdbdbd", linewidth=0.05, zorder=1,
                       missing_kwds={"color": "#f2f2f2"})
    dash.plot(ax=inset_ax, color="#333333", linewidth=0.5, zorder=3)
    coast.plot(ax=inset_ax, color="#333333", linewidth=0.4, zorder=3)
    add_flag_hatch(inset_ax, zorder=3)
    inset_ax.set_frame_on(True)
    for spine in inset_ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.7); spine.set_edgecolor("#333333")
    return inset_ax


def draw_main(ax, facecolors=None, value_col=None, cmap=None, norm=None):
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(mx0, mx1); ax.set_ylim(my0, my1)
    prov.plot(ax=ax, facecolor="#f2f2f2", edgecolor="none", zorder=0)
    if facecolors is not None:
        g.plot(ax=ax, facecolor=facecolors, edgecolor="#cccccc", linewidth=0.03, zorder=1)
    else:
        g.plot(ax=ax, column=value_col, cmap=cmap, norm=norm,
               edgecolor="#cccccc", linewidth=0.03, zorder=1,
               missing_kwds={"color": "#f2f2f2"})
    dash.plot(ax=ax, color="#333333", linewidth=0.8, zorder=3)
    coast.plot(ax=ax, color="#333333", linewidth=0.5, zorder=3)
    prov.plot(ax=ax, facecolor="none", edgecolor="#888888", linewidth=0.25, zorder=2)
    add_flag_hatch(ax, zorder=4)


def add_scalebar(ax):
    """500 km 比例尺（Albers 投影单位为米）+ 指北针"""
    x_bar = mx0 + 0.03 * (mx1 - mx0)
    y_bar = my0 + 0.035 * (my1 - my0)
    L = 500000.0
    ax.plot([x_bar, x_bar + L], [y_bar, y_bar], color="#333333", linewidth=2.2,
            solid_capstyle="butt", zorder=5)
    for xseg in (x_bar, x_bar + L / 2, x_bar + L):
        ax.plot([xseg, xseg], [y_bar - 25000, y_bar], color="#333333", linewidth=1.0, zorder=5)
    ax.text(x_bar + L / 2, y_bar + 45000, "500 km", ha="center", va="bottom",
            fontsize=7, color="#333333", zorder=5)
    x_n = mx1 - 0.05 * (mx1 - mx0)
    y_n = my0 + 0.06 * (my1 - my0)
    ax.annotate("", xy=(x_n, y_n + 120000), xytext=(x_n, y_n),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2), zorder=5)
    ax.text(x_n, y_n + 140000, "N", ha="center", va="bottom", fontsize=8,
            color="#333333", fontweight="bold", zorder=5)


def add_takeaway(fig, text, xy=(0.760, 0.60)):
    fig.text(xy[0], xy[1], text, fontsize=7.6, color="#1a1a1a", va="top", ha="left",
             linespacing=1.45,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f7f7",
                       edgecolor="#999999", linewidth=0.7))


def add_approval(fig):
    fig.text(0.995, 0.002, "Base map approval No. GS(2024)0650",
             ha="right", va="bottom", fontsize=6, color="#666666")


# ========== M1 四型分型地图 ==========
g["_color"] = g["typology"].map(TYPE_COLORS).fillna("#f2f2f2")

fig = plt.figure(figsize=(9.2, 6.4))
ax = fig.add_axes(MAIN_RECT)
draw_main(ax, facecolors=g["_color"])
add_scalebar(ax)

handles = [Patch(facecolor=TYPE_COLORS[k], edgecolor="#999999", label=TYPE_LABELS[k]) for k in ORDER]
handles.append(Patch(facecolor="#f2f2f2", edgecolor="#999999", label="No data"))
handles.append(FLAG_HANDLE)
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=LEGEND_XY,
           frameon=True, fontsize=7.4, framealpha=0.95, edgecolor="#666666",
           title="County typology (60-min Ga2SFCA)", title_fontsize=8, borderaxespad=0)

add_takeaway(fig,
    "236.5M residents in 781 counties\n"
    "(16.4% of population) lack critical-\n"
    "specialty uplift; 221.4M of them\n"
    "already have general emergency\n"
    "coverage — the primary targets for\n"
    "county-hospital specialty\n"
    "upgrade programs.",
    xy=(0.762, 0.575))

add_inset(fig, g, None, colors=True, prov_gdf=prov)
add_approval(fig)
fig.savefig(f"{FIGDIR}/Map1_typology_v7.png", dpi=600, facecolor="white")
fig.savefig(f"{FIGDIR}/Map1_typology_v7.pdf", facecolor="white")
plt.close(fig)
print("saved Map1_typology_v7")

# ========== M2 A_crit 连续色带 ==========
cmap = LinearSegmentedColormap.from_list("acrit", [
    "#ffffcc", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#0c2c84"])  # YlGnBu 扩展
g["A_crit_disp"] = g["A_crit"].astype(float) * 1e7
vals = g["A_crit_disp"]
pos = vals[vals > 0]
vmax = float(pos.quantile(0.95)) if len(pos) else 1.0
norm = Normalize(vmin=0, vmax=vmax)

fig = plt.figure(figsize=(9.2, 6.4))
ax = fig.add_axes(MAIN_RECT)
draw_main(ax, value_col="A_crit_disp", cmap=cmap, norm=norm)
add_sparse_stipple(ax)
add_scalebar(ax)

cbar_ax = fig.add_axes(CBAR_RECT)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("$A_{crit}$  ($\\times 10^{-7}$)", fontsize=8)
cbar.ax.tick_params(labelsize=7.2)
# 分位数参考线标注（信息密度）
for q, lab, col in [(0.5, "med", "#636363"), (0.9, "P90", "#b2182b")]:
    v = float(pos.quantile(q))
    if v < vmax:
        cbar.ax.axhline(v, color=col, linewidth=0.8, linestyle="--")
        cbar.ax.text(-1.4, v, f"{lab} {v:.1f}", fontsize=6.2, va="center",
                     ha="right", color=col)

fig.legend(handles=[FLAG_HANDLE, SPARSE_HANDLE], loc="upper left", bbox_to_anchor=(0.762, 0.615),
           frameon=True, fontsize=7.0, framealpha=0.95, edgecolor="#666666",
           borderaxespad=0, handlelength=2.4)

add_takeaway(fig,
    "Spatial inequality is\n"
    "substantial: population-\n"
    "weighted Gini(A$_{crit}$) = 0.379;\n"
    "western (29.5%) and north-\n"
    "eastern (28.4%) populations\n"
    "face the largest critical-care\n"
    "uplift gaps vs. the east (11.6%).",
    xy=(0.762, 0.46))

add_inset(fig, g.assign(A_crit=g["A_crit_disp"]), "A_crit", cmap=cmap, norm=norm, prov_gdf=prov)
add_approval(fig)
fig.savefig(f"{FIGDIR}/Map2_Acrit_v7.png", dpi=600, facecolor="white")
fig.savefig(f"{FIGDIR}/Map2_Acrit_v7.pdf", facecolor="white")
plt.close(fig)
print("saved Map2_Acrit_v7")
