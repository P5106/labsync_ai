"""STEP 2 - train the MODIS -> VIIRS harmonisation model (VIIRS is the reference sensor).

Idea: on every (day, 0.25deg cell) where MODIS and VIIRS were both observing AND MODIS detected something, learn
    E[ VIIRS count / FRP per satellite ]  =  f( MODIS statistics, latitude )
with gradient boosting (log target + bin calibration -> unbiased conditional means, so totals add up).

Cells where MODIS detected nothing do not exist in a MODIS-only period, so they cannot be predicted cell by cell; the share
of VIIRS activity that lives there is handled by a per-latitude "coverage-gap" factor (ml/coverage.py).

Validation is TEMPORAL: train on the early part of the record, test on the last ~2 months. The score that matters is the
(5 deg block x week) total: prediction from the MODIS-detected cells (x coverage factor) vs the TRUE VIIRS total of the
block, including the cells MODIS missed.
Baselines: (a) one global scale factor, (b) fitted power law (both get the same global coverage factor).

Run:  python -m ml.s2_train_harmonizer
Out:  ml/models/harmonizer_{count,frp}.joblib, data/processed/model_metrics.json (harmonizer section)
"""
import json
import time
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, r2_score

from ml import config as C
from ml.coverage import coverage_factor, coverage_gap
from ml.features import FEATURE_NAMES, cell_to_latlon, family_table, make_features  # noqa: F401
from ml.harmonize_core import add_model_inputs, join_platforms  # noqa: F401  (re-exported: s3 / tests import them from here)
from ml.model_defs import CalibratedLogModel

SPAN = C.N_LAT * C.N_LON
NOMINAL_VIIRS = C.NOMINAL_VIIRS   # harmonised unit = one Suomi-NPP detection (1.0)
RNG = np.random.default_rng(42)


def load_joined(day_lo=0, d=None):
    """Joined (day, cell) table for the whole record, or only days >= day_lo (long records are trained on a recent window).

    Day indices stay ABSOLUTE (relative to the record epoch) so the result lines up with the full table.
    """
    from datetime import date
    if d is None:
        d = dict(np.load(C.AGG_FILE, allow_pickle=False))
    epoch = date.fromisoformat(str(d["epoch"]))
    n_days = int(d["day"].max()) + 1
    if day_lo > 0:
        keep = d["day"] >= day_lo
        d = {k: (v[keep] if getattr(v, "ndim", 0) == 1 else v) for k, v in d.items()}
    t0 = time.time()
    t = join_platforms(d, n_days)
    print(f"joined table: {len(t):,} rows (days >= {day_lo}) [{time.time()-t0:.0f}s]")
    return t, epoch, n_days


def fit_hgb(X, y, seed=0):
    return CalibratedLogModel(seed=seed).fit(X, y)


def block_agg(day, cell, val, block_deg=5.0, week=7):
    """Sum a quantity over (5deg block x week) -> Series; used for the aggregate-agreement test."""
    ilat = cell // C.N_LON
    ilon = cell % C.N_LON
    per = int(block_deg / C.CELL_DEG)
    key = ((ilat // per) * 1000 + (ilon // per)) * 1000 + (day // week)
    return pd.Series(val).groupby(key).sum()


def agreement(p_day, p_cell, pred, t_day, t_cell, truth, min_truth=5.0):
    """Block-week agreement. `pred` lives on the rows where MODIS detected something; `truth` on ALL co-observed rows."""
    a = block_agg(p_day, p_cell, pred)
    b = block_agg(t_day, t_cell, truth)
    j = pd.concat([a, b], axis=1, keys=["p", "t"]).fillna(0)
    j = j[(j["t"] > 0) | (j["p"] > 0)]
    r_log = float(np.corrcoef(np.log1p(j["p"]), np.log1p(j["t"]))[0, 1])
    bias = float((j["p"].sum() - j["t"].sum()) / max(j["t"].sum(), 1e-9))
    big = j[j["t"] >= min_truth]
    mdape = float(np.median(np.abs(big["p"] - big["t"]) / big["t"])) if len(big) else float("nan")
    return {"r_log_blockweek": round(r_log, 4), "total_bias_pct": round(100 * bias, 2),
            "mdape_blockweek_pct": round(100 * mdape, 1), "n_blockweeks": int(len(j))}


def main():
    d_all = dict(np.load(C.AGG_FILE, allow_pickle=False))
    n_all = int(d_all["day"].max()) + 1
    lo = max(0, n_all - C.TRAIN_WINDOW_DAYS)          # long records (2000 -> today): learn the mapping on the recent window
    t, epoch, n_days = load_joined(lo, d_all)
    del d_all
    X, y_cnt, y_frp, co = add_model_inputs(t, epoch)
    day = t["day"].to_numpy()
    cell = t["cell"].to_numpy()
    has_m = t["m_cnt_raw"].to_numpy() > 0                       # rows that exist in a MODIS-only period
    lat, _ = cell_to_latlon(cell.astype(np.int64))
    m_cnt_pp, m_frp_pp = np.expm1(X[:, 0]), np.expm1(X[:, 1])  # MODIS per-satellite count / FRP
    print("rows:", len(t), "co-observed:", int(co.sum()), "co-observed with MODIS detections:", int((co & has_m).sum()))

    test_start = max(lo + int((n_days - lo) * 0.78), 1)   # last ~22 % of the window is held out
    train_end = test_start - 7                        # 1 week gap
    tr_all = np.where(co & (day <= train_end))[0]
    te_all = np.where(co & (day >= test_start))[0]
    tr = tr_all[has_m[tr_all]]
    te = te_all[has_m[te_all]]
    print(f"train days <= {train_end} ({epoch + timedelta(days=train_end)}), test days >= {test_start} "
          f"({epoch + timedelta(days=test_start)}); train rows {len(tr):,} (of {len(tr_all):,}), test rows {len(te):,} (of {len(te_all):,})")
    sub = RNG.choice(tr, size=min(len(tr), 2_000_000), replace=False)

    # coverage-gap factors measured on the TRAIN period only (so the test score is honest)
    cov_c = coverage_gap(lat[tr_all], y_cnt[tr_all], has_m[tr_all])
    cov_f = coverage_gap(lat[tr_all], y_frp[tr_all], has_m[tr_all])
    print("coverage-gap factors (count):", [round(f, 2) for f in cov_c["factors"]], "global", round(cov_c["global"], 2))

    t0 = time.time()
    m_cnt = fit_hgb(X[sub], y_cnt[sub])
    m_frp = fit_hgb(X[sub], y_frp[sub], seed=1)
    print(f"trained in {time.time()-t0:.0f}s  (iters {m_cnt.n_iter_}, {m_frp.n_iter_})")

    # ---------------- baselines (fit on the same MODIS-detected training sample) ----------------
    k_cnt = y_cnt[sub].sum() / max(m_cnt_pp[sub].sum(), 1e-9)
    k_frp = y_frp[sub].sum() / max(m_frp_pp[sub].sum(), 1e-9)
    pl = LinearRegression().fit(X[sub][:, [0]], np.log1p(y_cnt[sub]))   # log(1+V) = a + b log(1+M)
    pl_frp = LinearRegression().fit(X[sub][:, [1]], np.log1p(y_frp[sub]))

    def predict_all(rows):
        out = {}
        for name, Y, mdl, k, plm, col, cov, pp in (("cnt", y_cnt, m_cnt, k_cnt, pl, 0, cov_c, m_cnt_pp),
                                                   ("frp", y_frp, m_frp, k_frp, pl_frp, 1, cov_f, m_frp_pp)):
            out[name] = {
                "truth": Y[rows],
                "raw_modis": pp[rows],
                "scale": k * pp[rows],
                "powerlaw": np.expm1(plm.predict(X[rows][:, [col]])),
                "ml": mdl.predict(X[rows]),
                "cov": {"raw_modis": 1.0, "scale": cov["global"], "powerlaw": cov["global"],
                        "ml": coverage_factor(lat[rows], cov)},
            }
        return out

    P = predict_all(te)
    metrics = {"reference_sensor": "VIIRS",
               "trained_on": {"from": str(epoch + timedelta(days=lo)), "to": str(epoch + timedelta(days=train_end)), "rows": int(len(sub))},
               "tested_on": {"from": str(epoch + timedelta(days=test_start)), "to": str(epoch + timedelta(days=n_days - 1)),
                             "rows": int(len(te)), "rows_incl_modis_empty_cells": int(len(te_all))},
               "targets": {}}
    for name in ("cnt", "frp"):
        res = {}
        truth = P[name]["truth"]
        truth_all = (y_cnt if name == "cnt" else y_frp)[te_all]          # includes cells MODIS did not see
        for approach in ("raw_modis", "scale", "powerlaw", "ml"):
            pr = np.maximum(P[name][approach], 0)
            ag = agreement(day[te], cell[te], pr * P[name]["cov"][approach], day[te_all], cell[te_all], truth_all,
                           40.0 if name == "cnt" else 200.0)
            res[approach] = {
                "mae_celldays": round(float(mean_absolute_error(truth, pr)), 4),
                "r2_celldays": round(float(r2_score(truth, pr)), 4),
                **ag,
            }
        res["ml"]["poisson_deviance"] = round(float(mean_poisson_deviance(np.maximum(truth, 1e-6), np.maximum(P[name]["ml"], 1e-6))), 4)
        metrics["targets"]["count" if name == "cnt" else "frp"] = res
        print(name, json.dumps(res, indent=1))

    # sensor disparity (descriptive statistic used by the UI)
    allco = np.where(co)[0]
    share_cnt = float(y_cnt[allco][~has_m[allco]].sum() / max(y_cnt[allco].sum(), 1e-9))
    share_frp = float(y_frp[allco][~has_m[allco]].sum() / max(y_frp[allco].sum(), 1e-9))
    metrics["sensor_ratio"] = {
        "viirs_per_platform_over_modis_per_platform_counts": round(float(y_cnt[allco].sum() / max(m_cnt_pp[allco].sum(), 1e-9)), 3),
        "viirs_over_modis_frp": round(float(y_frp[allco].sum() / max(m_frp_pp[allco].sum(), 1e-9)), 3),
        "global_scale_cnt": round(float(k_cnt), 4), "global_scale_frp": round(float(k_frp), 4),   # V ~ k * M on MODIS-detected cells
        "powerlaw_count": {"a": round(float(pl.intercept_), 4), "b": round(float(pl.coef_[0]), 4)},
    }
    metrics["coverage_gap"] = {
        "viirs_count_share_in_modis_empty_cells_pct": round(100 * share_cnt, 1),
        "viirs_frp_share_in_modis_empty_cells_pct": round(100 * share_frp, 1),
        "count": cov_c, "frp": cov_f,
    }

    # feature importance (permutation, small sample)
    pi_rows = RNG.choice(te, size=min(len(te), 60_000), replace=False)
    pi = permutation_importance(m_cnt, X[pi_rows], np.log1p(y_cnt[pi_rows]), n_repeats=2, random_state=0,
                                scoring=lambda est, Xs, ys: -float(np.mean((np.log1p(est.predict(Xs)) - ys) ** 2)))
    metrics["feature_importance"] = sorted(
        [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(FEATURE_NAMES, pi.importances_mean)],
        key=lambda r: -r["importance"])

    # ---------------- refit on ALL co-observed rows so the shipped model uses the full record ----------------
    all_m = allco[has_m[allco]]
    full = RNG.choice(all_m, size=min(len(all_m), 2_500_000), replace=False)
    final_cnt = fit_hgb(X[full], y_cnt[full])
    final_frp = fit_hgb(X[full], y_frp[full], seed=1)
    fin_cov_c = coverage_gap(lat[allco], y_cnt[allco], has_m[allco])
    fin_cov_f = coverage_gap(lat[allco], y_frp[allco], has_m[allco])
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_cnt, "features": FEATURE_NAMES, "nominal_viirs": NOMINAL_VIIRS, "coverage": fin_cov_c}, C.HARM_MODEL_COUNT)
    joblib.dump({"model": final_frp, "features": FEATURE_NAMES, "nominal_viirs": NOMINAL_VIIRS, "coverage": fin_cov_f}, C.HARM_MODEL_FRP)

    prev = json.loads(C.METRICS_FILE.read_text()) if C.METRICS_FILE.exists() else {}
    prev["harmonizer"] = metrics
    prev["epoch"] = str(epoch)
    C.METRICS_FILE.write_text(json.dumps(prev, indent=2))
    print("saved models + metrics")


if __name__ == "__main__":
    main()
