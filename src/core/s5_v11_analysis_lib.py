# -*- coding: utf-8 -*-
"""Shared, database-free v11 aggregation and inequality functions."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RESTRICTED_ROOT = Path(os.environ.get("RESTRICTED_DATA_ROOT", PROJECT / "restricted_data"))
R = RESTRICTED_ROOT / "results"
POP_FILE = RESTRICTED_ROOT / "raw/worldpop_chn_2020_1km_grid.csv"
SPS = ["cardiology", "neurology", "neurosurgery", "critical_care_medicine",
       "trauma_orthopedics", "emergency_medicine"]
EPS = 1e-15
ADMIN_COLS = ["county_code", "county_name", "name", "city", "province",
              "area_km2", "pop_density", "region"]


class GridAggregator:
    def __init__(self):
        admin = pd.read_csv(R / "county_capability_v7.csv", encoding="utf-8-sig",
                            dtype={"county_code": str})
        assert len(admin) == 2848 and admin["county_code"].is_unique
        self.admin = admin[ADMIN_COLS].copy()
        self.codes = self.admin["county_code"].tolist()
        code_to_i = {c: i for i, c in enumerate(self.codes)}
        cmap = pd.read_csv(R / "grid_county_map.csv", dtype={"county_code": "string"})
        cmap["county_code"] = cmap["county_code"].str.replace(r"\.0$", "", regex=True)
        valid = cmap["county_code"].notna()
        cmap = cmap.loc[valid].reset_index(drop=True)
        self.grid_idx = cmap["grid_idx"].to_numpy(dtype=np.int64)
        self.county_idx = cmap["county_code"].map(code_to_i).to_numpy()
        assert not pd.isna(self.county_idx).any()
        self.county_idx = self.county_idx.astype(np.int64)
        pop = pd.read_csv(POP_FILE, usecols=["pop"])["pop"].to_numpy(dtype=np.float64)
        self.pop = pop[self.grid_idx]
        self.n_counties = len(self.codes)
        self.pop_county = np.bincount(self.county_idx, weights=self.pop,
                                      minlength=self.n_counties)
        assert np.allclose(self.pop_county, admin["pop"], rtol=1e-10, atol=1e-5)
        self.n_grids = len(cmap)
        print(f"Grid mapping: raw={len(pop):,}; county-mapped={self.n_grids:,}; counties={self.n_counties}", flush=True)

    def _a(self, filename):
        a = pd.read_csv(R / filename, usecols=["A"])["A"].to_numpy(dtype=np.float64)
        assert len(a) > int(self.grid_idx.max())
        return a[self.grid_idx]

    def aggregate(self, combined_files, l0_files):
        """Return county scores and true grid-population coverage estimands."""
        combined_grid = np.zeros(self.n_grids, dtype=np.float64)
        general_grid = np.zeros(self.n_grids, dtype=np.float64)
        any_sp = np.zeros(self.n_grids, dtype=bool)
        sum_combined = {sp: np.zeros(self.n_counties) for sp in SPS}
        sum_general = {sp: np.zeros(self.n_counties) for sp in SPS}
        cover_sp = {sp: np.zeros(self.n_counties) for sp in SPS}
        for sp in SPS:
            a = self._a(combined_files[sp])
            b = self._a(l0_files[sp])
            combined_grid += a / len(SPS)
            general_grid += b / len(SPS)
            any_sp |= a > EPS
            sum_combined[sp] = np.bincount(self.county_idx, weights=self.pop * a,
                                           minlength=self.n_counties)
            sum_general[sp] = np.bincount(self.county_idx, weights=self.pop * b,
                                          minlength=self.n_counties)
            cover_sp[sp] = np.bincount(self.county_idx, weights=self.pop * (a > EPS),
                                       minlength=self.n_counties)
            del a, b
        uplift_grid = combined_grid - general_grid
        out = self.admin.copy()
        out["pop"] = self.pop_county
        for sp in SPS:
            out[f"A_{sp}"] = sum_combined[sp] / self.pop_county
            out[f"L0_{sp}"] = sum_general[sp] / self.pop_county
            out[f"grid_pop_cover_{sp}"] = cover_sp[sp]
            out[f"cover_{sp}"] = cover_sp[sp] / self.pop_county
        out["A_crit"] = out[[f"A_{sp}" for sp in SPS]].mean(axis=1)
        out["A_general"] = out[[f"L0_{sp}" for sp in SPS]].mean(axis=1)
        out["critical_uplift"] = out["A_crit"] - out["A_general"]
        states = {
            "general": general_grid > EPS,
            "combined": combined_grid > EPS,
            "uplift": uplift_grid > EPS,
            "any_specialty": any_sp,
        }
        for name, state in states.items():
            covered = np.bincount(self.county_idx, weights=self.pop * state,
                                  minlength=self.n_counties)
            out[f"grid_pop_{name}"] = covered
            out[f"grid_share_{name}"] = covered / self.pop_county
        out["grid_pop_no_uplift"] = out["pop"] - out["grid_pop_uplift"]
        out["grid_share_no_uplift"] = out["grid_pop_no_uplift"] / out["pop"]
        out["cover_general"] = out["grid_share_general"]
        out["cover_crit"] = out["grid_share_combined"]
        out["cover_any_sp"] = out["grid_share_any_specialty"]
        out["typology"] = classify(out)
        return out


def classify(df):
    general = df["A_general"] > EPS
    uplift = df["critical_uplift"] > EPS
    return pd.Series(np.select(
        [general & uplift, general & ~uplift, ~general & uplift],
        ["dual_covered", "general_covered_critical_beyond", "critical_only"],
        default="dual_beyond"), index=df.index)


def _nonnegative_input(x):
    """Reject substantive signed inputs; round only EPS-sized negative dust to zero."""
    x = np.asarray(x, float)
    if np.any(np.isfinite(x) & (x < -EPS)):
        raise ValueError(f"Gini/Theil require nonnegative inputs; minimum={np.nanmin(x)}")
    return np.where(np.isfinite(x) & (x < 0), 0.0, x)


def gini(x, w):
    x, w = _nonnegative_input(x), np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[ok], w[ok]
    i = np.argsort(x, kind="mergesort")
    x, w = x[i], w[i]
    cw = np.cumsum(w); cx = np.cumsum(x * w)
    if cw[-1] == 0 or cx[-1] == 0:
        return np.nan
    cw = np.insert(cw / cw[-1], 0, 0.0)
    cx = np.insert(cx / cx[-1], 0, 0.0)
    return float(max(0.0, 1 - 2 * np.trapezoid(cx, cw)))


def theil_decomp(df, val, group="region"):
    x = _nonnegative_input(df[val].to_numpy(float))
    w = df["pop"].to_numpy(float)
    mu = np.average(x, weights=w)
    if mu <= 0:
        return np.nan, np.nan
    p = w / w.sum()
    ratio = x / mu
    total = float(np.sum(p * ratio * np.log(np.where(x > 0, ratio, 1e-12))))
    between = 0.0
    work = df[[group, "pop"]].copy()
    work[val] = x
    for _, d in work.groupby(group):
        wg = d["pop"].to_numpy(float); xg = d[val].to_numpy(float)
        mug = np.average(xg, weights=wg)
        between += (wg.sum() / w.sum()) * (mug / mu) * np.log(max(mug / mu, 1e-12))
    return total, float(between)


def inequality_rows(df, scenario):
    rows = []
    for col in ["A_general", "A_crit", "critical_uplift"] + [f"A_{sp}" for sp in SPS]:
        total, between = theil_decomp(df, col)
        rows.append({"scenario": scenario, "measure": col, "gini": gini(df[col], df["pop"]),
                     "theil": total, "between_region": between,
                     "between_share": between / total if total and total > 0 else np.nan})
    return rows


def weighted_quantile(values, weights, q):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values, kind="mergesort")
    v, w = values[order], weights[order]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def scenario_summary(df, scenario, main=None):
    from scipy import stats
    gap = df["critical_uplift"] <= EPS
    row = {
        "scenario": scenario, "counties": len(df), "population": df["pop"].sum(),
        "county_classified_no_uplift_counties": int(gap.sum()),
        "county_classified_no_uplift_population": df.loc[gap, "pop"].sum(),
        "county_classified_general_no_uplift_counties": int((gap & (df["A_general"] > EPS)).sum()),
        "county_classified_general_no_uplift_population": df.loc[gap & (df["A_general"] > EPS), "pop"].sum(),
        "grid_no_uplift_population": df["pop"].sum() - df["grid_pop_uplift"].sum(),
        "grid_general_covered_population": df["grid_pop_general"].sum(),
        "grid_combined_covered_population": df["grid_pop_combined"].sum(),
        "grid_uplift_population": df["grid_pop_uplift"].sum(),
    }
    for key in ["grid_no_uplift_population", "grid_general_covered_population",
                "grid_combined_covered_population", "grid_uplift_population"]:
        row[key.replace("population", "share")] = row[key] / row["population"]
    if main is not None:
        row["spearman_A_crit_vs_main"] = stats.spearmanr(df["A_crit"], main["A_crit"]).statistic
        row["spearman_uplift_vs_main"] = stats.spearmanr(df["critical_uplift"], main["critical_uplift"]).statistic
        row["uplift_flip_rate"] = float(np.mean((df["critical_uplift"] > EPS) !=
                                                (main["critical_uplift"] > EPS)))
        row["general_flip_rate"] = float(np.mean((df["A_general"] > EPS) !=
                                                 (main["A_general"] > EPS)))
    return row


def geographic_summaries(df, scenario):
    rows = []
    groupings = [("national", None), ("region", "region"), ("province", "province")]
    for level, col in groupings:
        groups = [("National", df)] if col is None else list(df.groupby(col, dropna=False))
        for name, g in groups:
            gap = g["critical_uplift"] <= EPS
            base = {"scenario": scenario, "level": level, "geography": name,
                    "counties": len(g), "population": g["pop"].sum(),
                    "county_classified_no_uplift_counties": int(gap.sum()),
                    "county_classified_no_uplift_population": g.loc[gap, "pop"].sum()}
            for metric in ["general", "combined", "uplift", "any_specialty"]:
                base[f"grid_pop_{metric}"] = g[f"grid_pop_{metric}"].sum()
                base[f"grid_share_{metric}"] = base[f"grid_pop_{metric}"] / base["population"]
            base["grid_no_uplift_population"] = base["population"] - base["grid_pop_uplift"]
            rows.append(base)
    return rows


def specialty_coverage_rows(df, scenario):
    rows = []
    for level, col in [("national", None), ("region", "region"),
                       ("province", "province"), ("county", "county_code")]:
        groups = [("National", df)] if col is None else list(df.groupby(col, dropna=False))
        for name, g in groups:
            for sp in SPS:
                covered = g[f"grid_pop_cover_{sp}"].sum()
                rows.append({"scenario": scenario, "level": level, "geography": name,
                             "specialty": sp, "population": g["pop"].sum(),
                             "covered_population": covered,
                             "covered_share": covered / g["pop"].sum()})
    return rows
