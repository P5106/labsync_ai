"""Burning-activity calendar statistics: baselines, critical periods, anomalies, monthly roll-ups, early warning.

Definitions (all on the HARMONISED, VIIRS-equivalent daily detection count of the AOI):
  tm7           trailing 7-day mean of the daily count (smooths overpass/cloud noise)
  critical      tm7 >= P90 of tm7 over the whole record (floor: 1 detection/day); runs >= 5 days, gaps <= 3 days merged
  anomaly       robust z-score of tm7 vs a baseline >= 2.5 (and tm7 >= 3/day)
  baseline      multi-year record (>= 2 seasons): same-season median of OTHER years (+-7 days)
                single-season record:            centred 91-day rolling median (what is "unusual" for this part of the year)
"""
from datetime import timedelta

import numpy as np
import pandas as pd

import config as cfg
from services.data_store import store
from services.series import aoi_daily, aoi_rows

K = cfg.THRESHOLD_SCALE        # absolute count thresholds below were tuned on the old MODIS-equivalent unit
MIN_CRIT_DAYS = 5
MAX_GAP = 3
Z_THRESHOLD = 2.5
FLOOR_PER_DAY = 1.0 * K


def _f(x, nd=2):
    """float -> rounded python float; NaN/inf/None -> None (valid JSON)."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def _runs(flag, min_len, max_gap):
    """Contiguous True runs, merging gaps <= max_gap and dropping runs shorter than min_len."""
    idx = np.nonzero(flag)[0]
    if len(idx) == 0:
        return []
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p - 1 <= max_gap:
            p = i
        else:
            runs.append((s, p))
            s = p = i
    runs.append((s, p))
    return [(a, b) for a, b in runs if b - a + 1 >= min_len]


def _baseline_rolling(tm7):
    s = pd.Series(tm7)
    med = s.rolling(91, center=True, min_periods=15).median()
    mad = s.rolling(91, center=True, min_periods=15).apply(lambda v: np.median(np.abs(v - np.median(v))), raw=True)
    return med.to_numpy(), (1.4826 * mad).to_numpy()


def _baseline_seasonal(tm7, dates):
    """Median / MAD of the same +-7 day window in the OTHER years."""
    years = np.array([d.year for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates])
    base = np.full(len(tm7), np.nan)
    scale = np.full(len(tm7), np.nan)
    for i in range(len(tm7)):
        dd = np.abs(doy - doy[i])
        dd = np.minimum(dd, 365 - dd)
        sel = (years != years[i]) & (dd <= 7)
        if sel.sum() >= 5:
            v = tm7[sel]
            m = np.median(v)
            base[i] = m
            scale[i] = 1.4826 * np.median(np.abs(v - m))
    return base, scale


def compute_baseline(tm7, dates):
    n_years = len({d.year for d in dates})
    if n_years >= 2 and len(dates) >= 365 + 180:
        base, scale = _baseline_seasonal(tm7, dates)
        kind = "seasonal-climatology (other years, +-7 days)"
        # days without enough comparison years fall back to the rolling baseline
        rb, rs = _baseline_rolling(tm7)
        miss = np.isnan(base)
        base[miss], scale[miss] = rb[miss], rs[miss]
    else:
        base, scale = _baseline_rolling(tm7)
        kind = "single-season rolling baseline (centred 91-day median)"
    return base, scale, kind


def build_summary(aoi, start=None, end=None):
    d0, d1 = store.clamp_range(start, end)
    ser = aoi_daily(aoi)
    n = store.n_days
    dates = [store.date_of(i) for i in range(n)]
    h = ser["h_cnt"]
    out = {
        "aoi": aoi.describe(),
        "range": {"start": str(dates[d0]), "end": str(dates[d1]), "days": d1 - d0 + 1},
        "record": {"start": str(dates[0]), "end": str(dates[-1]), "days": n},
    }
    if ser["n_rows"] == 0 or h.sum() <= 0:
        out["no_data"] = True
        out["message"] = "No active-fire detections in this area for the loaded record."
        out["daily"], out["monthly"], out["critical_periods"], out["anomalies"] = [], [], [], []
        out["stats"] = {"total_harmonized": 0, "total_modis_raw": 0, "total_viirs_raw": 0}
        out["early_warning"] = {"phase": "No activity", "level": 0}
        out["thresholds"] = {}
        return out
    out["no_data"] = False

    tm7 = pd.Series(h).rolling(7, min_periods=1).mean().to_numpy()
    frp_tm7 = pd.Series(ser["h_frp"]).rolling(7, min_periods=1).mean().to_numpy()
    p = {q: float(np.percentile(tm7, q)) for q in (50, 75, 90, 95)}
    thr = max(p[90], FLOOR_PER_DAY)
    crit_flag = tm7 >= thr
    runs = _runs(crit_flag, MIN_CRIT_DAYS, MAX_GAP)
    in_crit = np.zeros(n, dtype=bool)
    crit_periods = []
    total_all = float(h.sum())
    for a, b in runs:
        in_crit[a:b + 1] = True
        seg = h[a:b + 1]
        pk = int(a + np.argmax(seg))
        crit_periods.append({
            "start": str(dates[a]), "end": str(dates[b]), "days": int(b - a + 1),
            "peak_day": str(dates[pk]), "peak_value": _f(h[pk]), "total": _f(seg.sum(), 1),
            "share_of_record_pct": _f(100 * seg.sum() / total_all, 1),
            "frp_total_mw": _f(ser["h_frp"][a:b + 1].sum(), 0),
            "overlaps_selection": bool(b >= d0 and a <= d1),
        })

    base, scale, base_kind = compute_baseline(tm7, dates)
    sc = np.maximum(np.nan_to_num(scale, nan=0.0), np.sqrt(K * np.maximum(np.nan_to_num(base, nan=K), K)))
    z = (tm7 - np.nan_to_num(base, nan=np.median(tm7))) / sc
    anom = (z >= Z_THRESHOLD) & (tm7 >= 3.0 * K)

    pos = h[h > 0.5 * K]
    qs = np.percentile(pos, [50, 75, 90]) if len(pos) else np.array([1, 2, 3]) * K

    def level(v):
        if v < 0.5 * K:
            return 0
        return 1 + int(v > qs[0]) + int(v > qs[1]) + int(v > qs[2])

    daily = []
    for i in range(d0, d1 + 1):
        daily.append({
            "date": str(dates[i]), "modis": _f(ser["m_cnt"][i], 0), "viirs": _f(ser["v_cnt"][i], 0),
            "harmonized": _f(h[i]), "frp": _f(ser["h_frp"][i], 1), "cells": int(ser["cells"][i]),
            "tm7": _f(tm7[i]), "baseline": _f(base[i]), "z": _f(z[i]),
            "level": level(h[i]), "critical": bool(in_crit[i]), "anomaly": bool(anom[i]),
            "n_modis_sats": int(store.n_m_day[i]), "n_viirs_sats": int(store.n_v_day[i]),
            "source": "viirs" if store.n_v_day[i] > 0 else ("modis_converted" if store.n_m_day[i] > 0 else "none"),
        })

    # ---- monthly roll-up (selected range) ----
    df = pd.DataFrame({
        "date": pd.to_datetime([dates[i] for i in range(d0, d1 + 1)]),
        "h": h[d0:d1 + 1], "frp": ser["h_frp"][d0:d1 + 1], "m": ser["m_cnt"][d0:d1 + 1], "v": ser["v_cnt"][d0:d1 + 1],
        "crit": in_crit[d0:d1 + 1], "anom": anom[d0:d1 + 1],
    })
    df["ym"] = df["date"].dt.to_period("M")
    tot_sel = float(df["h"].sum()) or 1.0
    monthly = []
    for ym, g in df.groupby("ym"):
        dim = ym.days_in_month
        pk = g.loc[g["h"].idxmax()]
        crit_days = int(g["crit"].sum())
        month_mean = float(g["h"].mean())
        monthly.append({
            "month": ym.strftime("%b %Y"), "label": ym.strftime("%b"), "ym": str(ym),
            "harmonized": _f(g["h"].sum(), 1), "modis": _f(g["m"].sum(), 0), "viirs": _f(g["v"].sum(), 0),
            "frp": _f(g["frp"].sum(), 0), "mean_daily": _f(month_mean),
            "peak_day": str(pk["date"].date()), "peak_value": _f(pk["h"]),
            "fire_days": int((g["h"] > 0.5 * K).sum()), "days_covered": int(len(g)), "partial": bool(len(g) < dim),
            "critical_days": crit_days, "anomaly_days": int(g["anom"].sum()),
            "share_pct": _f(100 * g["h"].sum() / tot_sel, 1),
            "threshold90_mean_daily": _f(thr),
            "is_critical": bool(crit_days >= 7 or month_mean >= thr),
        })

    # ---- headline stats (selected range) ----
    rows = aoi_rows(aoi, d0, d1)
    active_cells = int(len(np.unique(store.cell[rows]))) if len(rows) else 0
    hs = h[d0:d1 + 1]
    pk = int(d0 + np.argmax(hs))
    stats = {
        "total_harmonized": _f(hs.sum(), 1), "total_modis_raw": _f(ser["m_cnt"][d0:d1 + 1].sum(), 0),
        "total_viirs_raw": _f(ser["v_cnt"][d0:d1 + 1].sum(), 0), "total_frp_mw": _f(ser["h_frp"][d0:d1 + 1].sum(), 0),
        "mean_daily": _f(hs.mean()), "peak_day": str(dates[pk]), "peak_value": _f(h[pk]),
        "fire_days": int((hs > 0.5 * K).sum()), "active_cells": active_cells,
        "critical_days": int(in_crit[d0:d1 + 1].sum()),
        "viirs_to_modis_ratio": _f(ser["v_cnt"][d0:d1 + 1].sum() / max(ser["m_cnt"][d0:d1 + 1].sum(), 1), 2),
        "mean_frp_per_detection": _f(ser["h_frp"][d0:d1 + 1].sum() / max(hs.sum(), 1e-9), 1),
        # days of the selection that exist only as MODIS records, converted to the VIIRS scale by the ML harmonizer
        "converted_days": int(((store.n_v_day[d0:d1 + 1] == 0) & (store.n_m_day[d0:d1 + 1] > 0)).sum()),
        "viirs_first_day": next((str(dates[i]) for i in range(n) if store.n_v_day[i] > 0), None),
    }

    # ---- early-warning status as of the end of the selected range ----
    cur = float(tm7[d1])
    prev = float(tm7[d1 - 7]) if d1 >= 7 else float("nan")
    pct_rank = float((tm7 <= cur).mean() * 100)
    if cur < 0.2 * K:
        phase, lvl = "No recent activity", 0
    elif cur >= thr:
        phase, lvl = "Critical burning window", 3
    elif cur >= max(p[75], FLOOR_PER_DAY):
        phase, lvl = "Elevated activity", 2
    elif cur >= max(p[50], 0.2 * K):
        phase, lvl = "Active season", 1
    else:
        phase, lvl = "Background level", 0
    unusual = bool(z[d1] >= Z_THRESHOLD and cur >= 3.0 * K)
    if unusual and lvl < 2:
        phase, lvl = "Unusual activity for this time of year", 2
    frp_med = float(np.median(frp_tm7[frp_tm7 > 0])) if (frp_tm7 > 0).any() else 0.0
    early = {
        "as_of": str(dates[d1]), "phase": phase, "level": lvl,
        "current_7d_mean": _f(cur), "threshold_p90": _f(thr), "pct_vs_threshold": _f(100 * (cur - thr) / thr, 0),
        "percentile_rank": _f(pct_rank, 0), "week_over_week_pct": _f(100 * (cur - prev) / max(prev, 0.5 * K), 0) if np.isfinite(prev) else None,
        "z_score": _f(z[d1]), "baseline": _f(base[d1]),
        "frp_7d_mean_mw": _f(frp_tm7[d1], 0), "frp_anomaly_mw": _f(frp_tm7[d1] - frp_med, 0),
        "in_critical_period": bool(in_crit[d1]), "unusual_for_season": unusual,
    }

    out.update({
        "stats": stats, "daily": daily, "monthly": monthly, "critical_periods": crit_periods,
        "anomalies": sorted([{"date": str(dates[i]), "z": _f(z[i]), "tm7": _f(tm7[i]), "baseline": _f(base[i])}
                             for i in range(d0, d1 + 1) if anom[i]], key=lambda r: -r["z"])[:15],
        "thresholds": {"p50": _f(p[50]), "p75": _f(p[75]), "p90": _f(thr), "p95": _f(p[95]),
                       "level_cuts": [_f(x) for x in qs], "baseline_kind": base_kind,
                       "n_years": len({d.year for d in dates})},
        "early_warning": early,
    })
    return out
