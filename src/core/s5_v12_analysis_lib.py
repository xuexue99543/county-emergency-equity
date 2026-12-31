# -*- coding: utf-8 -*-
"""Database-free aggregation, inequality and grid audits for the v12 gradient."""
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
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
EPS = 1e-15
ADMIN_COLS = ["county_code", "county_name", "name", "city", "province",
              "area_km2", "pop_density", "region"]
TYPOLOGIES = ["dual_covered", "general_covered_critical_beyond", "critical_only", "dual_beyond"]


def lambda_tag(value):
    return f"{value:.2f}".replace(".", "p")


def scenario_name(value):
    return f"lambda_{lambda_tag(value)}"


def combined_files(lam):
    t = lambda_tag(lam)
    return {sp: f"grid_acc_v12_{sp}_lambda_{t}.csv" for sp in SPS}


def classify(df):
    general = df["A_general"] > EPS
    uplift = df["critical_uplift"] > EPS
    return pd.Series(np.select(
        [general & uplift, general & ~uplift, ~general & uplift],
        ["dual_covered", "general_covered_critical_beyond", "critical_only"],
        default="dual_beyond"), index=df.index)


class GridAggregator:
    """Precompute the fixed L0 side once, then pair each lambda on identical cells."""
    def __init__(self):
        admin = pd.read_csv(R / "county_capability_v7.csv", encoding="utf-8-sig",
                            dtype={"county_code": str})
        assert len(admin) == 2848 and admin["county_code"].is_unique
        self.admin = admin[ADMIN_COLS].copy()
        self.codes = self.admin["county_code"].tolist()
        code_to_i = {c: i for i, c in enumerate(self.codes)}
        cmap = pd.read_csv(R / "grid_county_map.csv", dtype={"county_code": "string"})
        cmap["county_code"] = cmap["county_code"].str.replace(r"\.0$", "", regex=True)
        cmap = cmap.loc[cmap["county_code"].notna()].reset_index(drop=True)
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
        self.general_grid = np.zeros(self.n_grids, dtype=np.float64)
        self.general_score = {}
        self.general_cover = {}
        for sp in SPS:
            b = self._a(f"grid_acc_v7_{sp}_l0only.csv")
            self.general_grid += b / len(SPS)
            self.general_score[sp] = np.bincount(
                self.county_idx, weights=self.pop * b, minlength=self.n_counties) / self.pop_county
            self.general_cover[sp] = np.bincount(
                self.county_idx, weights=self.pop * (b > EPS), minlength=self.n_counties)
        self.grid_pop_general = np.bincount(
            self.county_idx, weights=self.pop * (self.general_grid > EPS), minlength=self.n_counties)
        print(f"Grid mapping: raw={len(pop):,}; county-mapped={self.n_grids:,}; counties={self.n_counties}", flush=True)

    def _a(self, filename):
        a = pd.read_csv(R / filename, usecols=["A"])["A"].to_numpy(dtype=np.float64)
        assert len(a) > int(self.grid_idx.max())
        return a[self.grid_idx]

    def aggregate(self, lam):
        combined_grid = np.zeros(self.n_grids, dtype=np.float64)
        any_sp = np.zeros(self.n_grids, dtype=bool)
        combined_score, combined_cover = {}, {}
        for sp in SPS:
            a = self._a(combined_files(lam)[sp])
            combined_grid += a / len(SPS)
            any_sp |= a > EPS
            combined_score[sp] = np.bincount(
                self.county_idx, weights=self.pop * a, minlength=self.n_counties) / self.pop_county
            combined_cover[sp] = np.bincount(
                self.county_idx, weights=self.pop * (a > EPS), minlength=self.n_counties)
            del a
        uplift_grid = combined_grid - self.general_grid
        out = self.admin.copy()
        out["pop"] = self.pop_county
        for sp in SPS:
            out[f"A_{sp}"] = combined_score[sp]
            out[f"L0_{sp}"] = self.general_score[sp]
            out[f"grid_pop_cover_{sp}"] = combined_cover[sp]
            out[f"cover_{sp}"] = combined_cover[sp] / self.pop_county
            out[f"grid_pop_general_cover_{sp}"] = self.general_cover[sp]
            out[f"general_cover_{sp}"] = self.general_cover[sp] / self.pop_county
        out["A_crit"] = out[[f"A_{sp}" for sp in SPS]].mean(axis=1)
        out["A_general"] = out[[f"L0_{sp}" for sp in SPS]].mean(axis=1)
        out["critical_uplift"] = out["A_crit"] - out["A_general"]
        states = {
            "general": self.general_grid > EPS,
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
        out.insert(0, "lambda", lam)
        out.insert(0, "scenario", scenario_name(lam))
        assert out["critical_uplift"].min() >= -EPS, f"Substantive negative uplift at lambda={lam}"
        assert np.allclose(out["critical_uplift"], out["A_crit"] - out["A_general"], atol=1e-20)
        return out


def _nonnegative_input(x):
    x = np.asarray(x, float)
    if np.any(np.isfinite(x) & (x < -EPS)):
        raise ValueError(f"Gini/Theil require nonnegative inputs; minimum={np.nanmin(x)}")
    return np.where(np.isfinite(x) & (x < 0), 0.0, x)


def gini(x, w):
    """Population-weighted Gini; Lorenz curves explicitly include (0,0)."""
    x, w = _nonnegative_input(x), np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[ok], w[ok]
    i = np.argsort(x, kind="mergesort")
    x, w = x[i], w[i]
    cw = np.cumsum(w)
    cx = np.cumsum(x * w)
    if len(cw) == 0 or cw[-1] == 0 or cx[-1] == 0:
        return np.nan
    cw = np.insert(cw / cw[-1], 0, 0.0)
    cx = np.insert(cx / cx[-1], 0, 0.0)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(max(0.0, 1 - 2 * integrate(cx, cw)))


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
        wg = d["pop"].to_numpy(float)
        xg = d[val].to_numpy(float)
        mug = np.average(xg, weights=wg)
        between += (wg.sum() / w.sum()) * (mug / mu) * np.log(max(mug / mu, 1e-12))
    return total, float(between)


def inequality_rows(df, lam):
    rows = []
    for col in ["A_general", "A_crit", "critical_uplift"] + [f"A_{sp}" for sp in SPS]:
        total, between = theil_decomp(df, col)
        rows.append({"scenario": scenario_name(lam), "lambda": lam, "measure": col,
                     "gini": gini(df[col], df["pop"]), "theil": total,
                     "between_region": between, "within_region": total - between,
                     "between_share": between / total if total and total > 0 else np.nan})
    return rows


def scenario_summary(df, lam, main=None):
    from scipy import stats
    gap = df["critical_uplift"] <= EPS
    general_positive = df["A_general"] > EPS
    row = {
        "scenario": scenario_name(lam), "lambda": lam,
        "counties": len(df), "population": df["pop"].sum(),
        "county_classified_no_uplift_counties": int(gap.sum()),
        "county_classified_no_uplift_population": df.loc[gap, "pop"].sum(),
        "county_classified_general_no_uplift_counties": int((gap & general_positive).sum()),
        "county_classified_general_no_uplift_population": df.loc[gap & general_positive, "pop"].sum(),
        "grid_no_uplift_population": df["grid_pop_no_uplift"].sum(),
        "grid_general_covered_population": df["grid_pop_general"].sum(),
        "grid_combined_covered_population": df["grid_pop_combined"].sum(),
        "grid_uplift_population": df["grid_pop_uplift"].sum(),
    }
    for key in ["grid_no_uplift_population", "grid_general_covered_population",
                "grid_combined_covered_population", "grid_uplift_population"]:
        row[key.replace("population", "share")] = row[key] / row["population"]
    if main is not None:
        up = df["critical_uplift"] > EPS
        up_main = main["critical_uplift"] > EPS
        ge = df["A_general"] > EPS
        ge_main = main["A_general"] > EPS
        row.update({
            "spearman_A_crit_vs_main": stats.spearmanr(df["A_crit"], main["A_crit"]).statistic,
            "spearman_uplift_vs_main": stats.spearmanr(df["critical_uplift"], main["critical_uplift"]).statistic,
            "uplift_flip_counties": int((up != up_main).sum()),
            "uplift_flip_rate": float(np.mean(up != up_main)),
            "uplift_gain_vs_main_counties": int((up & ~up_main).sum()),
            "uplift_loss_vs_main_counties": int((~up & up_main).sum()),
            "general_flip_counties": int((ge != ge_main).sum()),
            "general_flip_rate": float(np.mean(ge != ge_main)),
        })
    return row


def geographic_summaries(df, lam):
    rows = []
    for level, col in [("national", None), ("region", "region"), ("province", "province")]:
        groups = [("National", df)] if col is None else list(df.groupby(col, dropna=False))
        for name, g in groups:
            gap = g["critical_uplift"] <= EPS
            base = {"scenario": scenario_name(lam), "lambda": lam, "level": level, "geography": name,
                    "counties": len(g), "population": g["pop"].sum(),
                    "county_classified_no_uplift_counties": int(gap.sum()),
                    "county_classified_no_uplift_population": g.loc[gap, "pop"].sum()}
            for metric in ["general", "combined", "uplift", "any_specialty"]:
                base[f"grid_pop_{metric}"] = g[f"grid_pop_{metric}"].sum()
                base[f"grid_share_{metric}"] = base[f"grid_pop_{metric}"] / base["population"]
            base["grid_no_uplift_population"] = base["population"] - base["grid_pop_uplift"]
            base["grid_share_no_uplift"] = base["grid_no_uplift_population"] / base["population"]
            rows.append(base)
    return rows


def typology_rows(df, lam):
    rows = []
    for level, col in [("national", None), ("region", "region"), ("province", "province")]:
        groups = [("National", df)] if col is None else list(df.groupby(col))
        for name, g in groups:
            for typ in TYPOLOGIES:
                h = g[g["typology"] == typ]
                rows.append({"scenario": scenario_name(lam), "lambda": lam,
                             "level": level, "geography": name, "typology": typ,
                             "counties": len(h), "population": h["pop"].sum(),
                             "population_share": h["pop"].sum() / g["pop"].sum(),
                             "estimand": "county-classified population, not resident grid coverage"})
    return rows


def migration_rows(df, lam, main):
    ct = pd.crosstab(main["typology"], df["typology"]).reindex(
        index=TYPOLOGIES, columns=TYPOLOGIES, fill_value=0)
    rows = []
    for before in TYPOLOGIES:
        for after in TYPOLOGIES:
            rows.append({"scenario": scenario_name(lam), "lambda": lam,
                         "main_typology": before, "scenario_typology": after,
                         "counties": int(ct.loc[before, after])})
    return rows


def weighted_quantile(values, weights, q):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values, kind="mergesort")
    v, w = values[order], weights[order]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def coverage_distribution(df, lam):
    rows = []
    metrics = ["grid_share_general", "grid_share_combined", "grid_share_uplift"] + [f"cover_{s}" for s in SPS]
    for metric in metrics:
        for weighting in ["unweighted_counties", "population_weighted"]:
            for q in [0, .1, .25, .5, .75, .9, 1]:
                value = (df[metric].quantile(q) if weighting == "unweighted_counties"
                         else weighted_quantile(df[metric], df["pop"], q))
                rows.append({"scenario": scenario_name(lam), "lambda": lam,
                             "metric": metric, "weighting": weighting, "quantile": q,
                             "within_county_population_share": value})
        rows.append({"scenario": scenario_name(lam), "lambda": lam,
                     "metric": metric, "weighting": "unweighted_counties", "quantile": "mean",
                     "within_county_population_share": df[metric].mean()})
    return rows


def specialty_coverage_rows(df, lam):
    rows = []
    for level, col in [("national", None), ("region", "region"),
                       ("province", "province"), ("county", "county_code")]:
        groups = [("National", df)] if col is None else list(df.groupby(col, dropna=False))
        for name, g in groups:
            for sp in SPS:
                covered = g[f"grid_pop_cover_{sp}"].sum()
                general = g[f"grid_pop_general_cover_{sp}"].sum()
                rows.append({"scenario": scenario_name(lam), "lambda": lam,
                             "level": level, "geography": name, "specialty": sp,
                             "population": g["pop"].sum(), "covered_population": covered,
                             "covered_share": covered / g["pop"].sum(),
                             "general_covered_population": general,
                             "general_covered_share": general / g["pop"].sum()})
    return rows


def audit_grid_files(chunk_size=250000):
    """Chunked endpoint and cell-wise monotonicity audit without full-grid memory."""
    rows = []
    for sp in SPS:
        names = [f"grid_acc_v12_{sp}_lambda_{lambda_tag(x)}.csv" for x in LAMBDAS]
        refs = [f"grid_acc_v7_{sp}_confonly.csv", f"grid_acc_v7_{sp}_d60.csv"]
        readers = [pd.read_csv(R / f, usecols=["A"], chunksize=chunk_size) for f in names + refs]
        n = 0
        max_decrease = np.zeros(len(LAMBDAS) - 1)
        substantive = np.zeros(len(LAMBDAS) - 1, dtype=np.int64)
        dust = np.zeros(len(LAMBDAS) - 1, dtype=np.int64)
        max0 = max1 = 0.0
        mismatch0 = mismatch1 = 0
        for chunks in zip(*readers):
            a = [c["A"].to_numpy(float) for c in chunks]
            assert len({len(x) for x in a}) == 1
            n += len(a[0])
            for j in range(len(LAMBDAS) - 1):
                delta = a[j + 1] - a[j]
                if len(delta):
                    max_decrease[j] = min(max_decrease[j], float(delta.min()))
                    substantive[j] += int((delta < -EPS).sum())
                    dust[j] += int(((delta < 0) & (delta >= -EPS)).sum())
            d0 = np.abs(a[0] - a[-2])
            d1 = np.abs(a[-1] - a[-3])
            max0 = max(max0, float(d0.max(initial=0)))
            max1 = max(max1, float(d1.max(initial=0)))
            mismatch0 += int((~np.isclose(a[0], a[-2], rtol=1e-12, atol=1e-18)).sum())
            mismatch1 += int((~np.isclose(a[-1], a[-3], rtol=1e-12, atol=1e-18)).sum())
        assert n == 10827239
        row = {"specialty": sp, "raw_grid_rows": n,
               "lambda0_vs_v7_confonly_max_abs_A_diff": max0,
               "lambda0_vs_v7_confonly_not_close_cells": mismatch0,
               "lambda1_vs_v7_main_max_abs_A_diff": max1,
               "lambda1_vs_v7_main_not_close_cells": mismatch1,
               "endpoint_pass": mismatch0 == 0 and mismatch1 == 0,
               "substantive_monotonic_violations": int(substantive.sum()),
               "negative_EPS_dust_cells": int(dust.sum())}
        for j, lam in enumerate(LAMBDAS[1:]):
            row[f"min_delta_lambda_{lambda_tag(lam)}_minus_previous"] = max_decrease[j]
            row[f"substantive_violations_lambda_{lambda_tag(lam)}"] = int(substantive[j])
        rows.append(row)
        print("GRID_AUDIT", row, flush=True)
    out = pd.DataFrame(rows)
    assert out["endpoint_pass"].all()
    assert (out["substantive_monotonic_violations"] == 0).all()
    return out
