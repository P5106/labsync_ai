"""Gridded map layers aggregated on the fly for the current view / date window."""
import numpy as np

import config as cfg
from services.data_store import store

MODE_FIELD = {("harmonized", "count"): "h_cnt", ("harmonized", "frp"): "h_frp",
              ("modis", "count"): "m_cnt", ("modis", "frp"): "m_frp",
              ("viirs", "count"): "v_cnt", ("viirs", "frp"): "v_frp"}
FRP_PAIR = {"harmonized": ("h_frp", "h_cnt"), "modis": ("m_frp", "m_cnt"), "viirs": ("v_frp", "v_cnt")}


def factor_for_zoom(zoom):
    if zoom <= 3:
        return 8
    if zoom <= 5:
        return 4
    if zoom <= 7:
        return 2
    return 1


def cells(bbox, d0, d1, mode="harmonized", metric="count", zoom=5, aoi=None, confidence="all"):
    """`mode` = the sensor selection: harmonized | modis | viirs | terra | aqua | snpp.

    Single satellites, and any raw view with a confidence filter, come from the per-satellite table (sensor_service).
    The harmonised product is built from ML-converted values and cannot be filtered by confidence.
    """
    from services import sensor_service
    notes = []
    if mode == "harmonized" and confidence != "all":
        notes.append("The confidence filter applies to raw sensor views. The harmonized layer is built from quality-filtered "
                     "detections (MODIS confidence >= 30, VIIRS not 'low') plus ML-converted values, so it is shown unfiltered.")
        confidence = "all"
    if mode not in ("harmonized", "modis", "viirs") or confidence != "all":
        res = sensor_service.platform_cells(bbox, d0, d1, mode, metric, confidence, zoom)
        res["notes"] = notes + res.get("notes", [])
        return res
    if metric != "frp_mean" and (mode, metric) not in MODE_FIELD:
        raise ValueError("mode must be harmonized|modis|viirs|terra|aqua|snpp and metric count|frp|frp_mean")
    res = _cells_harmonized_table(bbox, d0, d1, mode, metric, zoom, aoi)
    res["notes"] = notes
    res["sensor"], res["confidence"], res["metric"] = mode, confidence, metric
    return res


HARM_FIELDS = ["south", "west", "value", "modis", "viirs", "harmonized", "frp_harmonized", "cell_days"]


def _cells_harmonized_table(bbox, d0, d1, mode, metric, zoom, aoi=None):
    s, w, n, e = bbox
    sl = store.row_slice(d0, d1)
    lat, lon = store.lat_c[sl], store.lon_c[sl]
    m = (lat >= s - 0.125) & (lat <= n + 0.125) & (lon >= w - 0.125) & (lon <= e + 0.125)
    if aoi is not None:
        m &= aoi.mask(lat, lon)
    idx = np.nonzero(m)[0] + sl.start
    k = factor_for_zoom(zoom)
    if len(idx) == 0:
        return {"cell_deg": k * cfg.CELL_DEG, "cells": [], "max": 0, "total": 0, "fields": HARM_FIELDS}
    while True:
        ila = (store.ilat[idx] // k).astype(np.int64)
        ilo = (store.ilon[idx] // k).astype(np.int64)
        key = ila * 100000 + ilo
        uniq, inv = np.unique(key, return_inverse=True)
        if len(uniq) <= cfg.MAX_MAP_CELLS or k >= 64:
            break
        k *= 2
    if metric == "frp_mean":                                  # intensity: MW per (VIIRS-equivalent) detection
        fn, cn = FRP_PAIR[mode]
        num = np.bincount(inv, weights=getattr(store, fn)[idx].astype(np.float64))
        den = np.bincount(inv, weights=getattr(store, cn)[idx].astype(np.float64))
        val = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    else:
        val = np.bincount(inv, weights=getattr(store, MODE_FIELD[(mode, metric)])[idx].astype(np.float64))
    hs = np.bincount(inv, weights=store.h_cnt[idx].astype(np.float64))
    ms = np.bincount(inv, weights=store.m_cnt[idx].astype(np.float64))
    vs = np.bincount(inv, weights=store.v_cnt[idx].astype(np.float64))
    fr = np.bincount(inv, weights=store.h_frp[idx].astype(np.float64))
    nd = np.bincount(inv)
    size = k * cfg.CELL_DEG
    south = -90.0 + (uniq // 100000) * size
    west = -180.0 + (uniq % 100000) * size
    keep = val > 0
    out = [[round(float(south[i]), 4), round(float(west[i]), 4), round(float(val[i]), 2), round(float(ms[i]), 0),
            round(float(vs[i]), 0), round(float(hs[i]), 1), round(float(fr[i]), 0), int(nd[i])]
           for i in np.nonzero(keep)[0]]
    return {"cell_deg": size, "cells": out, "max": float(val.max()), "total": float(val.sum()),
            "fields": HARM_FIELDS}
