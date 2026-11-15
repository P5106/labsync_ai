"""7-day ML outlook (early warning) from ml/s4_train_risk.py output, aggregated over an AOI or a map window."""
from datetime import timedelta

import numpy as np

import config as cfg
from services.data_store import store

K = cfg.THRESHOLD_SCALE        # count thresholds were tuned on the old MODIS-equivalent unit
SURGE_RATIO, SURGE_MIN = 2.0, 10.0 * K


def _centres(r):
    lat = -90.0 + (r["ilat"].astype(np.float64) + 0.5)
    lon = -180.0 + (r["ilon"].astype(np.float64) + 0.5)
    return lat, lon


def _level(forecast, base):
    ratio = forecast / np.maximum(base, K)
    lvl = np.zeros(len(forecast), dtype=np.int8)
    lvl[(ratio >= 1.25) & (forecast >= 5 * K)] = 1
    lvl[(ratio >= 1.6) & (forecast >= 8 * K)] = 2
    lvl[(ratio >= SURGE_RATIO) & (forecast >= SURGE_MIN)] = 3
    return lvl, ratio


LABELS = ["Normal", "Rising", "High", "Surge expected"]


def _pick(source="auto"):
    """-> (risk arrays, as_of date, kind). `auto` uses whichever forecast is newer: the live one (FIRMS NRT) or the archive one."""
    from services.live_service import live
    arch = store.risk
    arch_as_of = store.date_of(int(arch["as_of_day"])) if arch is not None else None
    lr, l_as_of = live.risk_arrays()
    if source == "live":
        return (lr, l_as_of, "live") if lr is not None else (None, None, "live")
    if source == "archive":
        return arch, arch_as_of, "archive"
    if lr is not None and (arch_as_of is None or l_as_of >= arch_as_of):
        return lr, l_as_of, "live"
    return arch, arch_as_of, "archive"


def _meta(as_of, kind):
    return {"as_of": str(as_of), "valid_from": str(as_of + timedelta(days=1)), "valid_to": str(as_of + timedelta(days=7)),
            "source": kind}


def outlook_for_aoi(aoi, source="auto"):
    r, as_of, kind = _pick(source)
    if r is None:
        return {"available": False, "source": kind}
    lat, lon = _centres(r)
    m = aoi.contains_points(lat, lon)
    out = {"available": True, **_meta(as_of, kind), "metrics": store.metrics.get("risk", {})}
    if not m.any():
        out.update({"cells": 0, "forecast_7d": 0, "last_7d": 0, "prev_7d": 0, "weekly_baseline": 0, "ratio": 0,
                    "surge_cells": 0, "level": 0, "label": "No active cells", "top_cells": []})
        return out
    f, l7, p7, b = r["forecast7"][m], r["last7"][m], r["prev7"][m], r["base_week"][m]
    lvl, ratio = _level(f, b)
    tot_f, tot_b = float(f.sum()), float(b.sum())
    agg_lvl, agg_ratio = _level(np.array([tot_f]), np.array([tot_b]))
    top = np.argsort(-f)[:8]
    la, lo = lat[m], lon[m]
    out.update({
        "cells": int(m.sum()), "forecast_7d": round(tot_f, 1), "last_7d": round(float(l7.sum()), 1),
        "prev_7d": round(float(p7.sum()), 1), "weekly_baseline": round(tot_b, 1),
        "ratio": round(float(agg_ratio[0]), 2), "surge_cells": int((lvl == 3).sum()),
        "level": int(agg_lvl[0]), "label": LABELS[int(agg_lvl[0])],
        "top_cells": [{"lat": float(la[i]), "lon": float(lo[i]), "forecast": round(float(f[i]), 1),
                       "last_7d": round(float(l7[i]), 1), "ratio": round(float(ratio[i]), 2), "level": int(lvl[i])}
                      for i in top],
    })
    return out


def risk_cells(bbox, source="auto"):
    """Forecast cells inside [south, west, north, east] for the map overlay."""
    r, as_of, kind = _pick(source)
    if r is None:
        return {"available": False, "cells": []}
    lat, lon = _centres(r)
    s, w, n, e = bbox
    m = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
    f, l7, b = r["forecast7"][m], r["last7"][m], r["base_week"][m]
    lvl, ratio = _level(f, b)
    keep = np.nonzero((f >= K))[0]
    cells = [[float(lat[m][i] - 0.5), float(lon[m][i] - 0.5), round(float(f[i]), 1), round(float(l7[i]), 1),
              round(float(ratio[i]), 2), int(lvl[i])] for i in keep]
    cells.sort(key=lambda c: -c[2])
    return {"available": True, **_meta(as_of, kind), "cell_deg": 1.0, "cells": cells[:5000],
            "fields": ["south", "west", "forecast7", "last7", "ratio", "level"]}
