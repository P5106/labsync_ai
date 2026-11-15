"""STEP 4 - early-warning model: forecast next-7-day harmonised burning activity per 1 deg cell.

Features use ONLY data up to day t (no leakage): last 1/7/14/28-day harmonised counts, week-over-week trend,
cell activity-to-date, days since last detection, 3x3 neighbourhood activity, latitude / longitude.
Target: sum of harmonised detections over days t+1 .. t+7  (cells active in the last 28 days).

Validation: time split (train early, test last ~2 months) against two baselines
  persistence  (next week = last week)   and   climatology (cell's mean weekly level to date).
Also reports a "surge detection" AUC: can the forecast flag cells whose next week is >= 2x their recent level?

Run:  python -m ml.s4_train_risk
Out:  ml/models/risk_model.joblib, data/processed/risk_latest.npz, metrics (risk section)
"""
import json
from datetime import timedelta
from datetime import date

import joblib
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from ml import config as C
from ml.model_defs import CalibratedLogModel

BLOCK = int(1.0 / C.CELL_DEG)   # 4 base cells per 1 degree
NLAT1, NLON1 = 180, 360
HORIZON = 7
FEATURES = ["log_s1", "log_s7", "log_s14", "log_s28", "trend", "log_mean_to_date", "days_since", "log_nb7", "lat", "lon"]
K = C.THRESHOLD_SCALE                      # count thresholds were tuned on the old MODIS-equivalent unit
SURGE_RATIO, SURGE_MIN = 2.0, 10.0 * K


def dense_series(d, n_days):
    ilat = (d["cell"] // C.N_LON) // BLOCK
    ilon = (d["cell"] % C.N_LON) // BLOCK
    flat = d["day"].astype(np.int64) * (NLAT1 * NLON1) + ilat.astype(np.int64) * NLON1 + ilon
    arr = np.bincount(flat, weights=d["h_cnt"].astype(np.float64), minlength=n_days * NLAT1 * NLON1)
    return arr.reshape(n_days, NLAT1, NLON1).astype(np.float32)


def window_sums(D):
    """cum[t] = sum of days 0..t-1 ; returns helper to get sum over (t-k, t]."""
    cum = np.zeros((D.shape[0] + 1,) + D.shape[1:], dtype=np.float64)
    np.cumsum(D, axis=0, out=cum[1:])
    return cum


def build_features(D, cum, ts, cells_mask_fn=None):
    """Return X, row index info for every t in ts for cells active in the last 28 days."""
    T = D.shape[0]
    lat_g = (np.arange(NLAT1) - 90 + 0.5)[:, None] * np.ones((1, NLON1))
    lon_g = (np.arange(NLON1) - 180 + 0.5)[None, :] * np.ones((NLAT1, 1))
    last_seen = np.full((NLAT1, NLON1), -999, dtype=np.int32)
    rows_X, rows_t, rows_i, rows_j, rows_y = [], [], [], [], []
    ts_set = set(ts)
    for t in range(T):
        active_now = D[t] > 0
        last_seen[active_now] = t
        if t not in ts_set:
            continue
        s1 = D[t].astype(np.float64)
        s7 = cum[t + 1] - cum[max(t + 1 - 7, 0)]
        s14 = cum[t + 1] - cum[max(t + 1 - 14, 0)]
        s28 = cum[t + 1] - cum[max(t + 1 - 28, 0)]
        mask = s28 > 0
        if not mask.any():
            continue
        prev7 = s14 - s7
        trend = (s7 - prev7) / (s7 + prev7 + K)
        mean_week = cum[t + 1] / (t + 1) * 7.0
        nb7 = uniform_filter(s7, size=3, mode="constant") * 9.0
        days_since = np.clip(t - last_seen, 0, 60)
        ii, jj = np.nonzero(mask)
        X = np.column_stack([
            np.log1p(s1[ii, jj]), np.log1p(s7[ii, jj]), np.log1p(s14[ii, jj]), np.log1p(s28[ii, jj]),
            trend[ii, jj], np.log1p(mean_week[ii, jj]), days_since[ii, jj], np.log1p(nb7[ii, jj]),
            lat_g[ii, jj], lon_g[ii, jj],
        ]).astype(np.float32)
        rows_X.append(X)
        rows_t.append(np.full(len(ii), t, dtype=np.int32))
        rows_i.append(ii.astype(np.int16))
        rows_j.append(jj.astype(np.int16))
        if t + HORIZON < T:
            rows_y.append((cum[t + 1 + HORIZON] - cum[t + 1])[ii, jj])
        else:
            rows_y.append(np.full(len(ii), np.nan))
    if not rows_X:
        return (np.zeros((0, len(FEATURES)), dtype=np.float32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int16),
                np.zeros(0, dtype=np.int16), np.zeros(0, dtype=np.float32))
    return (np.vstack(rows_X), np.concatenate(rows_t), np.concatenate(rows_i), np.concatenate(rows_j),
            np.concatenate(rows_y).astype(np.float32))


def forecast_at(model, D, cum, t, mean_week=None):
    """Next-7-day forecast per active 1 deg cell as of day index t of the dense series D.

    mean_week: optional (180, 360) array replacing the "mean to date" feature. Left at None for the live forecast: the mean over the
    ~5-week live window is in-distribution (training rows start 28 days into the record) and, checked on the shipped 2025 data, gives
    totals within ~10 % of the full-history forecast (per-cell log-correlation 0.99); an archive climatology that does not match the
    live season/location made forecasts far too low.
    Returns dict of arrays: ilat, ilon, forecast7, last7, prev7, base_week.
    """
    X, _, I_, J_, _ = build_features(D, cum, [t])
    if len(X) == 0:
        z = np.zeros(0, dtype=np.float32)
        return {"ilat": np.zeros(0, dtype=np.int16), "ilon": np.zeros(0, dtype=np.int16), "forecast7": z, "last7": z,
                "prev7": z, "base_week": z}
    if mean_week is not None:
        X[:, FEATURES.index("log_mean_to_date")] = np.log1p(mean_week[I_, J_]).astype(np.float32)
    p7 = model.predict(X)
    last7 = np.expm1(X[:, 1])
    prev7 = np.expm1(X[:, 2]) - last7
    return {"ilat": I_, "ilon": J_, "forecast7": p7.astype(np.float32), "last7": last7.astype(np.float32),
            "prev7": np.maximum(prev7, 0).astype(np.float32), "base_week": (np.expm1(X[:, 3]) / 4.0).astype(np.float32)}


def main():
    d = dict(np.load(C.HARM_FILE))
    epoch_full = date.fromisoformat(str(d["epoch"]))
    n_full = int(d["day"].max()) + 1
    lo = max(0, n_full - C.RISK_TRAIN_DAYS)          # long records (2000 -> today): the dense 1 deg series covers a recent window only
    if lo > 0:
        keep = d["day"] >= lo
        d = {"cell": d["cell"][keep], "day": (d["day"][keep] - lo).astype(np.int32), "h_cnt": d["h_cnt"][keep]}
    epoch = epoch_full + timedelta(days=lo)          # day 0 of the window
    n_days = n_full - lo
    D = dense_series(d, n_days)
    cum = window_sums(D)
    print("dense", D.shape, "total", D.sum())

    X, T_, I_, J_, y = build_features(D, cum, range(28, n_days))
    has_y = ~np.isnan(y)
    print("rows", len(X), "with target", int(has_y.sum()))

    split = int((n_days - HORIZON) * 0.78)
    tr = np.where(has_y & (T_ <= split - HORIZON))[0]
    te = np.where(has_y & (T_ >= split))[0]
    rng = np.random.default_rng(7)
    tr_s = rng.choice(tr, size=min(len(tr), 1_500_000), replace=False)
    model = CalibratedLogModel(seed=3).fit(X[tr_s], y[tr_s])
    pred = model.predict(X[te])
    s7 = np.expm1(X[te, 1])
    s28 = np.expm1(X[te, 3])
    mean_week = np.expm1(X[te, 5])
    persistence = s7
    climatology = mean_week
    yt = y[te]

    def score(p):
        return {"mae": round(float(mean_absolute_error(yt, p)), 3), "r2": round(float(r2_score(yt, p)), 4),
                "r_log": round(float(np.corrcoef(np.log1p(p), np.log1p(yt))[0, 1]), 4),
                "total_bias_pct": round(100 * float((p.sum() - yt.sum()) / yt.sum()), 2)}

    base = s28 / 4.0
    surge = (yt >= SURGE_MIN) & (yt >= SURGE_RATIO * np.maximum(base, K))
    elig = (np.maximum(pred, s7) >= K)
    metrics = {
        "horizon_days": HORIZON, "grid_deg": 1.0,
        "trained_on": {"from": str(epoch + timedelta(days=28)), "to": str(epoch + timedelta(days=split - HORIZON)),
                       "rows": int(len(tr_s))},
        "tested_on": {"from": str(epoch + timedelta(days=split)), "to": str(epoch + timedelta(days=n_days - 1 - HORIZON)),
                      "rows": int(len(te))},
        "ml": score(pred), "persistence": score(persistence), "climatology": score(climatology),
        "surge_definition": f"next-7-day total >= {SURGE_MIN:.0f} (VIIRS-eq. detections) and >= {SURGE_RATIO:.0f}x the trailing 4-week weekly mean",
        "surge_rate_pct": round(100 * float(surge.mean()), 2),
    }
    if 0 < surge.sum() < len(surge):
        metrics["surge_auc"] = {
            "ml": round(float(roc_auc_score(surge[elig], (pred / (base + K))[elig])), 4),
            "persistence": round(float(roc_auc_score(surge[elig], (s7 / (base + K))[elig])), 4),
        }
    print(json.dumps(metrics, indent=1))

    # ---------- refit on every labelled row, forecast the week after the last observed day ----------
    all_l = np.where(has_y)[0]
    pick = rng.choice(all_l, size=min(len(all_l), 1_800_000), replace=False)   # ONE index set for X and y
    final = CalibratedLogModel(seed=3).fit(X[pick], y[pick])
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "horizon": HORIZON}, C.RISK_MODEL)

    last = n_days - 1
    XL, TL, IL, JL, _ = build_features(D, cum, [last])
    p7 = final.predict(XL)
    last7 = np.expm1(XL[:, 1])
    prev7 = np.expm1(XL[:, 2]) - last7
    base_week = np.expm1(XL[:, 3]) / 4.0
    np.savez_compressed(
        C.RISK_FILE,
        ilat=IL, ilon=JL, forecast7=p7.astype(np.float32), last7=last7.astype(np.float32),
        prev7=np.maximum(prev7, 0).astype(np.float32), base_week=base_week.astype(np.float32),
        as_of_day=np.array(last + lo), epoch=np.array(str(epoch_full)),     # as_of_day is relative to the record epoch
    )
    metrics["as_of"] = str(epoch + timedelta(days=last))
    metrics["forecast_cells"] = int(len(p7))
    prev = json.loads(C.METRICS_FILE.read_text()) if C.METRICS_FILE.exists() else {}
    prev["risk"] = metrics
    C.METRICS_FILE.write_text(json.dumps(prev, indent=2))
    print("saved risk model; forecast cells:", len(p7), "as of", metrics["as_of"])


if __name__ == "__main__":
    main()
