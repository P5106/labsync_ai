"""CSV / GeoJSON exports for an AOI and date window."""
import csv
import io
import json

import numpy as np

import config as cfg
from services import calendar_stats
from services.data_store import store
from services.map_service import MODE_FIELD
from services.series import aoi_rows


def daily_csv(aoi, start, end):
    s = calendar_stats.build_summary(aoi, start, end)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["date", "modis_raw_detections", "viirs_raw_detections", "harmonized_viirs_equivalent_detections",
                "harmonized_frp_mw", "active_cells", "trailing_7d_mean", "baseline", "z_score",
                "activity_level_0_4", "critical_period", "anomaly"])
    for d in s.get("daily", []):
        w.writerow([d["date"], d["modis"], d["viirs"], d["harmonized"], d["frp"], d["cells"], d["tm7"], d["baseline"],
                    d["z"], d["level"], int(d["critical"]), int(d["anomaly"])])
    return buf.getvalue()


def cells_geojson(aoi, start, end, mode="harmonized", metric="count"):
    d0, d1 = store.clamp_range(start, end)
    rows = aoi_rows(aoi, d0, d1)
    feats = []
    if len(rows):
        cell = store.cell[rows].astype(np.int64)
        uniq, inv = np.unique(cell, return_inverse=True)
        val = np.bincount(inv, weights=getattr(store, MODE_FIELD[(mode, metric)])[rows].astype(np.float64))
        ms = np.bincount(inv, weights=store.m_cnt[rows].astype(np.float64))
        vs = np.bincount(inv, weights=store.v_cnt[rows].astype(np.float64))
        hs = np.bincount(inv, weights=store.h_cnt[rows].astype(np.float64))
        fr = np.bincount(inv, weights=store.h_frp[rows].astype(np.float64))
        for i, c in enumerate(uniq):
            s = -90.0 + (c // cfg.N_LON) * cfg.CELL_DEG
            wst = -180.0 + (c % cfg.N_LON) * cfg.CELL_DEG
            n, e = s + cfg.CELL_DEG, wst + cfg.CELL_DEG
            feats.append({"type": "Feature",
                          "geometry": {"type": "Polygon", "coordinates": [[[wst, s], [e, s], [e, n], [wst, n], [wst, s]]]},
                          "properties": {"modis_raw": float(ms[i]), "viirs_raw": float(vs[i]),
                                         "harmonized_count": round(float(hs[i]), 2), "harmonized_frp_mw": round(float(fr[i]), 1),
                                         "mode_value": round(float(val[i]), 2)}})
    return json.dumps({"type": "FeatureCollection",
                       "properties": {"start": str(store.date_of(d0)), "end": str(store.date_of(d1)),
                                      "unit": "SNPP-equivalent detections (1 unit = one Suomi-NPP detection) per 0.25 degree cell",
                                      "mode": mode, "metric": metric},
                       "features": feats})
