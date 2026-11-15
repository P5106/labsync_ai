"""Coverage-gap factor: the one thing that makes MODIS -> VIIRS conversion different from VIIRS -> MODIS.

VIIRS (375 m) detects small fires in cells where MODIS (1 km) detects NOTHING. In the shipped data that is ~37 % of all
VIIRS detections. In a period when only MODIS flew, those cells have no MODIS record at all, so the model never even
sees them and a sum over "cells MODIS saw" under-counts VIIRS-scale activity.

Fix: on the overlap period measure, per latitude band,

    g = (sum of VIIRS over ALL cell-days) / (sum of VIIRS over cell-days where MODIS detected something)

and multiply the model's MODIS-only-era prediction by g. The factor is >= 1.
"""
import numpy as np

from ml import config as C


def _band(lat, edges):
    return np.clip(np.searchsorted(edges, np.asarray(lat, dtype=np.float64), side="right") - 1, 0, len(edges) - 2)


def coverage_gap(lat, y, has_modis, n_min=2000):
    """lat, y (VIIRS per-platform value), has_modis (bool) for co-observed rows -> {"edges", "factors", "global"}."""
    edges = np.array(C.COVERAGE_BAND_EDGES, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    has_modis = np.asarray(has_modis, dtype=bool)
    g_global = float(np.clip(y.sum() / max(y[has_modis].sum(), 1e-9), 1.0, 10.0))
    band = _band(lat, edges)
    factors = []
    for b in range(len(edges) - 1):
        m = band == b
        seen = y[m & has_modis].sum()
        ok = m.sum() >= n_min and seen > 0
        factors.append(float(np.clip(y[m].sum() / seen, 1.0, 10.0)) if ok else g_global)
    return {"edges": edges.tolist(), "factors": factors, "global": g_global}


def coverage_factor(lat, cov):
    """Per-row multiplier for latitudes `lat` (array) from a coverage_gap() dict."""
    edges = np.array(cov["edges"], dtype=np.float64)
    return np.array(cov["factors"], dtype=np.float64)[_band(lat, edges)]
