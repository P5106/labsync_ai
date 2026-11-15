"""Per-satellite views built on the original observation metadata (see sensor_store.py).

  platform_cells()   map layer for ONE satellite / a family, with an optional confidence class filter
  cell_detail()      everything we know about one map block: per-satellite summary + the individual cell-day records
  aoi_breakdown()    sensor-wise activity of an AOI (monthly stacks, FRP / intensity, confidence split)
  disagreement()     where MODIS and VIIRS report a different SPATIAL pattern of fire activity

Nothing here converts or mixes confidence scales: MODIS (0-100) and VIIRS (l/n/h) are reported side by side.
"""
from collections import OrderedDict
from datetime import timedelta

import numpy as np

import config as cfg
from services.data_store import store
from services.sensor_store import (BY_ID, CONFIDENCE_DEFINITIONS, MODIS_IDS, PLATFORMS, SENSOR_SELECTION, VIIRS_IDS,
                                   class_counts, fmt_minute, sensors)

METRICS = ("count", "frp", "frp_mean")
_MASKS = OrderedDict()


def _ready():
    if not sensors.loaded:
        raise ValueError(f"per-satellite data is not available ({sensors.error or 'not loaded'}); "
                         "harmonized, MODIS-family and VIIRS-family views still work")


def _zoom_factor(zoom):
    from services.map_service import factor_for_zoom
    return factor_for_zoom(zoom)


def _aoi_mask(aoi):
    k = aoi.key()
    if k in _MASKS:
        _MASKS.move_to_end(k)
        return _MASKS[k]
    m = aoi.mask(sensors.uniq_lat, sensors.uniq_lon)
    _MASKS[k] = m
    if len(_MASKS) > 32:
        _MASKS.popitem(last=False)
    return m


def _f(x, nd=1):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


# ============================================================================== map layer
def platform_cells(bbox, d0, d1, sensor, metric="count", confidence="all", zoom=5):
    _ready()
    ids = SENSOR_SELECTION.get(sensor)
    if ids is None:
        raise ValueError(f"unknown sensor '{sensor}'")
    if metric not in METRICS:
        raise ValueError("metric must be count|frp|frp_mean")
    if confidence not in ("all", "high", "nominal", "low"):
        raise ValueError("confidence must be all|high|nominal|low")
    notes = []
    eff_conf = confidence
    if metric != "count" and confidence != "all":
        notes.append("Fire radiative power is stored per cell-day, not per confidence class - the FRP views therefore "
                     "include all quality-filtered detections regardless of the confidence filter.")
        eff_conf = "all"
    if confidence == "low" and not sensors.has_low:
        notes.append("Low-confidence detections are removed by the quality filter (MODIS < 30, VIIRS 'l') and were not "
                     "recorded in this archive. Re-download with `python -m ml.s0_fetch_firms --upgrade-schema` to record them.")

    s, w, n, e = bbox
    sl = sensors.row_slice(d0, d1)
    keep = np.isin(sensors.plat[sl], ids)
    lat = -90.0 + (sensors.ilat[sl].astype(np.float32) + 0.5) * cfg.CELL_DEG
    lon = -180.0 + (sensors.ilon[sl].astype(np.float32) + 0.5) * cfg.CELL_DEG
    keep &= (lat >= s - 0.125) & (lat <= n + 0.125) & (lon >= w - 0.125) & (lon <= e + 0.125)
    idx = np.nonzero(keep)[0] + sl.start
    k = _zoom_factor(zoom)
    fields = ["south", "west", "value", "count", "frp", "high_conf", "cell_days"]
    base = {"cell_deg": k * cfg.CELL_DEG, "cells": [], "max": 0, "total": 0, "fields": fields, "sensor": sensor,
            "confidence": confidence, "metric": metric, "notes": notes}
    if len(idx) == 0:
        return base
    while True:
        ila = (sensors.ilat[idx] // k).astype(np.int64)
        ilo = (sensors.ilon[idx] // k).astype(np.int64)
        key = ila * 100000 + ilo
        uniq, inv = np.unique(key, return_inverse=True)
        if len(uniq) <= cfg.MAX_MAP_CELLS or k >= 64:
            break
        k *= 2
    cnt_all = sensors.cnt[idx].astype(np.float64)
    cls = class_counts(cnt_all, sensors.hi[idx].astype(np.float64), sensors.low[idx].astype(np.float64), eff_conf)
    c_sum = np.bincount(inv, weights=cls)
    all_sum = np.bincount(inv, weights=cnt_all)
    f_sum = np.bincount(inv, weights=sensors.frp_sum[idx].astype(np.float64))
    h_sum = np.bincount(inv, weights=sensors.hi[idx].astype(np.float64))
    nd = np.bincount(inv)
    if metric == "count":
        val = c_sum
    elif metric == "frp":
        val = f_sum
    else:                                                   # mean intensity: MW per detection
        val = np.divide(f_sum, all_sum, out=np.zeros_like(f_sum), where=all_sum > 0)
    size = k * cfg.CELL_DEG
    south = -90.0 + (uniq // 100000) * size
    west = -180.0 + (uniq % 100000) * size
    sel = np.nonzero(val > 0)[0]
    cells = [[round(float(south[i]), 4), round(float(west[i]), 4), round(float(val[i]), 2), int(c_sum[i]),
              round(float(f_sum[i]), 0), int(h_sum[i]), int(nd[i])] for i in sel]
    base.update({"cell_deg": size, "cells": cells, "max": float(val.max()) if len(val) else 0.0, "total": float(val.sum())})
    return base


# ============================================================================== block detail (popup)
def _platform_summary(idx, ids_selected=None):
    """Per-satellite summary of the row subset `idx` (indices into the sensor store)."""
    out = []
    for p in PLATFORMS:
        m = sensors.plat[idx] == p["id"]
        ii = idx[m]
        n = int(sensors.cnt[ii].sum()) if len(ii) else 0
        hi = int(sensors.hi[ii].sum()) if len(ii) else 0
        row = {"id": p["id"], "key": p["key"], "name": p["name"], "family": p["family"], "res_m": p["res_m"],
               "selected": ids_selected is None or p["id"] in ids_selected,
               "detections": n, "high_conf": hi, "nominal_conf": n - hi,
               "low_conf_dropped": int(sensors.low[ii].sum()) if (len(ii) and sensors.has_low) else None,
               "frp_total_mw": _f(sensors.frp_sum[ii].sum(), 1) if len(ii) else 0.0,
               "frp_max_mw": _f(sensors.frp_max[ii].max(), 1) if len(ii) else 0.0,
               "frp_mean_mw": _f(sensors.frp_sum[ii].sum() / n, 1) if n else None,
               "night": int(sensors.night[ii].sum()) if len(ii) else 0,
               "active_days": int(len(np.unique(sensors.day[ii]))) if len(ii) else 0,
               "cell_days": int(len(ii)), "time_utc_min": None, "time_utc_max": None}
        row["day"] = n - row["night"]
        if len(ii) and sensors.has_time:
            tmin = sensors.tmin[ii]
            tmax = sensors.tmax[ii]
            if (tmin >= 0).any():
                row["time_utc_min"] = fmt_minute(tmin[tmin >= 0].min())
                row["time_utc_max"] = fmt_minute(tmax.max())
        out.append(row)
    return out


def cell_detail(south, west, size, d0, d1, sensor="harmonized", max_records=40):
    _ready()
    ids = SENSOR_SELECTION.get(sensor)
    k = max(1, int(round(size / cfg.CELL_DEG)))
    ila0 = int(round((south + 90.0) / cfg.CELL_DEG))
    ilo0 = int(round((west + 180.0) / cfg.CELL_DEG))
    sl = sensors.row_slice(d0, d1)
    il, io = sensors.ilat[sl], sensors.ilon[sl]
    m = (il >= ila0) & (il < ila0 + k) & (io >= ilo0) & (io < ilo0 + k)
    idx = np.nonzero(m)[0] + sl.start
    out = {"block": {"south": round(south, 4), "west": round(west, 4), "size_deg": size,
                     "center_lat": round(south + size / 2, 4), "center_lon": round(west + size / 2, 4)},
           "window": {"start": str(store.date_of(d0)), "end": str(store.date_of(d1))},
           "platforms": _platform_summary(idx, ids), "confidence_definitions": CONFIDENCE_DEFINITIONS,
           "has_low_confidence": sensors.has_low, "has_acquisition_time": sensors.has_time}

    # harmonised view of the same block (family level + the VIIRS-equivalent number)
    hs = store.row_slice(d0, d1)
    hm = ((store.ilat[hs] >= ila0) & (store.ilat[hs] < ila0 + k) & (store.ilon[hs] >= ilo0) & (store.ilon[hs] < ilo0 + k))
    hi_ = np.nonzero(hm)[0] + hs.start
    out["harmonized"] = {"modis_raw": int(store.m_cnt[hi_].sum()), "viirs_raw": int(store.v_cnt[hi_].sum()),
                         "harmonized_count": _f(store.h_cnt[hi_].sum(), 1), "harmonized_frp_mw": _f(store.h_frp[hi_].sum(), 0),
                         "modis_converted": _f(store.c_cnt[hi_].sum(), 1)}

    # individual cell-day records of the selected satellite(s) - the finest granularity the archive keeps
    sel = idx if ids is None else idx[np.isin(sensors.plat[idx], ids)]
    order = np.lexsort((-sensors.frp_sum[sel], -sensors.day[sel]))
    top = sel[order][:max_records]
    recs = []
    for r in top:
        cl = -90.0 + (int(sensors.ilat[r]) + 0.5) * cfg.CELL_DEG
        co = -180.0 + (int(sensors.ilon[r]) + 0.5) * cfg.CELL_DEG
        n = int(sensors.cnt[r])
        p = BY_ID[int(sensors.plat[r])]
        t0, t1 = int(sensors.tmin[r]), int(sensors.tmax[r])
        recs.append({
            "date": str(store.date_of(int(sensors.day[r]))), "satellite": p["name"], "family": p["family"], "res_m": p["res_m"],
            "lat": round(cl, 3), "lon": round(co, 3), "detections": n, "high_conf": int(sensors.hi[r]),
            "nominal_conf": n - int(sensors.hi[r]), "low_conf_dropped": int(sensors.low[r]) if sensors.has_low else None,
            "frp_total_mw": _f(sensors.frp_sum[r], 1), "frp_max_mw": _f(sensors.frp_max[r], 1),
            "night": int(sensors.night[r]), "day": n - int(sensors.night[r]),
            "time_utc": (f"{fmt_minute(t0)}–{fmt_minute(t1)}" if t0 >= 0 else None)})
    out["records"] = recs
    out["records_total"] = int(len(sel))
    out["records_shown"] = len(recs)
    return out


# ============================================================================== AOI breakdown (calendar tab)
def aoi_breakdown(aoi, start=None, end=None):
    _ready()
    d0, d1 = store.clamp_range(start, end)
    sl = sensors.row_slice(d0, d1)
    mask = _aoi_mask(aoi)[sensors.cell_inv[sl]]
    idx = np.nonzero(mask)[0] + sl.start
    dates = [store.date_of(i) for i in range(d0, d1 + 1)]
    ym = np.array([d.year * 12 + d.month - 1 for d in dates])
    months = sorted(set(ym.tolist()))
    pos = {m: i for i, m in enumerate(months)}
    mi = np.vectorize(pos.get)(ym[sensors.day[idx] - d0]) if len(idx) else np.zeros(0, int)

    totals = _platform_summary(idx)
    avail = sensors.availability()
    tot_n = sum(p["detections"] for p in totals) or 1
    tot_f = sum(p["frp_total_mw"] or 0 for p in totals) or 1
    for p in totals:
        p["share_pct"] = _f(100 * p["detections"] / tot_n, 1)
        p["frp_share_pct"] = _f(100 * (p["frp_total_mw"] or 0) / tot_f, 1)
        p["high_share_pct"] = _f(100 * p["high_conf"] / p["detections"], 1) if p["detections"] else None
        p["night_share_pct"] = _f(100 * p["night"] / p["detections"], 1) if p["detections"] else None
        p["available"] = bool(avail[p["id"]]["available"])

    monthly = []
    for mval in months:
        y, mo = divmod(mval, 12)
        first = [d for d, v in zip(dates, ym) if v == mval]
        full_first = first[0].replace(day=1)
        nxt = (full_first.replace(day=28) + timedelta(days=4)).replace(day=1)
        partial = first[0] != full_first or first[-1] != nxt - timedelta(days=1)
        monthly.append({"month": f"{y:04d}-{mo + 1:02d}", "label": full_first.strftime("%b %Y"), "partial": bool(partial),
                        "counts": {}, "frp": {}, "mean_frp": {}})
    for p in PLATFORMS:
        sel = sensors.plat[idx] == p["id"]
        c = np.bincount(mi[sel], weights=sensors.cnt[idx][sel].astype(np.float64), minlength=len(months)) if len(idx) else np.zeros(len(months))
        f = np.bincount(mi[sel], weights=sensors.frp_sum[idx][sel].astype(np.float64), minlength=len(months)) if len(idx) else np.zeros(len(months))
        for i, row in enumerate(monthly):
            row["counts"][p["key"]] = int(c[i])
            row["frp"][p["key"]] = _f(f[i], 0)
            row["mean_frp"][p["key"]] = _f(f[i] / c[i], 1) if c[i] > 0 else None

    conf = {}
    for fam, ids in (("MODIS", MODIS_IDS), ("VIIRS", VIIRS_IDS)):
        rows = [p for p in totals if p["id"] in ids]
        n = sum(r["detections"] for r in rows)
        hi = sum(r["high_conf"] for r in rows)
        conf[fam] = {"detections": n, "high": hi, "nominal": n - hi,
                     "low_dropped": (sum(r["low_conf_dropped"] or 0 for r in rows) if sensors.has_low else None),
                     "high_share_pct": _f(100 * hi / n, 1) if n else None}
    notes = []
    missing = [p["name"] for p in totals if not p["available"]]
    if missing:
        notes.append(f"No detections of {', '.join(missing)} exist in the loaded archive, so they cannot be shown.")
    return {"range": {"start": str(dates[0]), "end": str(dates[-1])}, "platforms": totals, "monthly": monthly,
            "confidence": conf, "confidence_definitions": CONFIDENCE_DEFINITIONS, "has_low_confidence": sensors.has_low,
            "has_acquisition_time": sensors.has_time, "notes": notes}


# ============================================================================== sensor disagreement
def disagreement(bbox, d0, d1, zoom=5, min_raw=3):
    """Per block: does MODIS report the same SPATIAL pattern of fire as VIIRS?

    Both sensors are first converted to their own share of the activity in the view (so the large 375 m vs 1 km difference
    in absolute counts does not matter):   sm = M_block / sum(M),   sv = V_block / sum(V).
    index = (sv - sm) / (sv + sm)   in [-1, 1]:   +1 only VIIRS sees fire here (MODIS blind spot, e.g. small fires),
    0 both agree on this block's share, -1 only MODIS sees fire here.
    """
    s, w, n, e = bbox
    sl = store.row_slice(d0, d1)
    lat, lon = store.lat_c[sl], store.lon_c[sl]
    m = (lat >= s - 0.125) & (lat <= n + 0.125) & (lon >= w - 0.125) & (lon <= e + 0.125)
    idx = np.nonzero(m)[0] + sl.start
    k = _zoom_factor(zoom)
    base = {"cell_deg": k * cfg.CELL_DEG, "cells": [], "max": 1.0, "total": 0.0,
            "fields": ["south", "west", "index", "modis", "viirs", "modis_share_pct", "viirs_share_pct", "cell_days"],
            "notes": [], "summary": None, "layer": "disagreement"}
    if len(idx) == 0:
        return base
    tm, tv = float(store.m_cnt[idx].sum()), float(store.v_cnt[idx].sum())
    if tm <= 0 or tv <= 0:
        base["notes"].append("Both MODIS and VIIRS must have detections in the view and date window to compare their patterns.")
        return base
    while True:
        ila = (store.ilat[idx] // k).astype(np.int64)
        ilo = (store.ilon[idx] // k).astype(np.int64)
        key = ila * 100000 + ilo
        uniq, inv = np.unique(key, return_inverse=True)
        if len(uniq) <= cfg.MAX_MAP_CELLS or k >= 64:
            break
        k *= 2
    M = np.bincount(inv, weights=store.m_cnt[idx].astype(np.float64))
    V = np.bincount(inv, weights=store.v_cnt[idx].astype(np.float64))
    nd = np.bincount(inv)
    sm, sv = M / tm, V / tv
    with np.errstate(divide="ignore", invalid="ignore"):
        ix = np.where(sm + sv > 0, (sv - sm) / (sm + sv), 0.0)
    ok = (M + V) >= min_raw
    size = k * cfg.CELL_DEG
    south = -90.0 + (uniq // 100000) * size
    west = -180.0 + (uniq % 100000) * size
    sel = np.nonzero(ok)[0]
    base["cells"] = [[round(float(south[i]), 4), round(float(west[i]), 4), round(float(ix[i]), 3), int(M[i]), int(V[i]),
                      round(float(100 * sm[i]), 3), round(float(100 * sv[i]), 3), int(nd[i])] for i in sel]
    base["cell_deg"] = size
    if len(sel):
        w_ = (sm + sv)[sel]                                         # weight blocks by how much activity they hold
        base["summary"] = {
            "blocks": int(len(sel)),
            "viirs_dominant_pct": _f(100 * w_[ix[sel] > 0.5].sum() / w_.sum(), 1),
            "modis_dominant_pct": _f(100 * w_[ix[sel] < -0.5].sum() / w_.sum(), 1),
            "agree_pct": _f(100 * w_[np.abs(ix[sel]) <= 0.5].sum() / w_.sum(), 1),
            "raw_modis": int(tm), "raw_viirs": int(tv)}
    base["notes"].append("Index compares each sensor's SHARE of the activity in view, not absolute counts: +1 = only VIIRS "
                         "detects fire in the block, -1 = only MODIS does, 0 = both give the block the same share.")
    return base
