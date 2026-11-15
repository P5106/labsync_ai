"""Shared MODIS -> VIIRS conversion logic used by the batch pipeline (s2 / s3) AND the live early warning (ml/live.py).

Keeping it in one place guarantees that a cell-day harmonised offline and the same cell-day harmonised live get the same value.
"""
import joblib
import numpy as np
import pandas as pd

from ml import config as C
from ml.coverage import coverage_factor
from ml.features import cell_to_latlon, family_table, make_features
from ml.model_defs import CalibratedLogModel  # noqa: F401  (needed to unpickle)

SPAN = C.N_LAT * C.N_LON


def join_platforms(d, n_days):
    """Platform-level cell-days (dict of arrays) -> one row per (day, cell) with MODIS-family and VIIRS-family statistics."""
    v, v_nplat_day = family_table(d, C.VIIRS_IDS, n_days)
    m, m_nplat_day = family_table(d, C.MODIS_IDS, n_days)
    idx = v.index.union(m.index)
    v = v.reindex(idx)
    m = m.reindex(idx)
    day = (idx.to_numpy() // SPAN).astype(np.int32)
    cell = (idx.to_numpy() % SPAN).astype(np.int32)
    t = pd.DataFrame({
        "day": day, "cell": cell,
        "v_cnt_raw": v["cnt_raw"].fillna(0).to_numpy(np.float32),
        "v_frp_raw": v["frp_raw"].fillna(0).to_numpy(np.float32),
        "m_cnt_raw": m["cnt_raw"].fillna(0).to_numpy(np.float32),
        "m_frp_raw": m["frp_raw"].fillna(0).to_numpy(np.float32),
        "n_v": v_nplat_day[day].astype(np.float32), "n_m": m_nplat_day[day].astype(np.float32),
    })
    return t


def add_model_inputs(t, epoch=None):
    """Per-platform normalisation + feature matrix. Returns (X, y_cnt, y_frp, mask_coobserved).

    X comes from MODIS statistics; y_* are the VIIRS per-satellite targets.
    """
    nv = np.maximum(t["n_v"].to_numpy(), 1)
    nm = np.maximum(t["n_m"].to_numpy(), 1)
    lat, _ = cell_to_latlon(t["cell"].to_numpy().astype(np.int64))
    X = make_features(t["m_cnt_raw"].to_numpy() / nm, t["m_frp_raw"].to_numpy() / nm, t["n_m"].to_numpy(), lat)
    y_cnt = t["v_cnt_raw"].to_numpy() / nv
    y_frp = t["v_frp_raw"].to_numpy() / nv
    co = (t["n_v"].to_numpy() > 0) & (t["n_m"].to_numpy() > 0)
    return X, y_cnt.astype(np.float32), y_frp.astype(np.float32), co


def load_models():
    return joblib.load(C.HARM_MODEL_COUNT), joblib.load(C.HARM_MODEL_FRP)


def harmonize_table(t, models=None):
    """Apply the trained models to a joined table.

    SNPP observed that day   -> harmonised = observed SNPP value x nominal (=1: the reference sensor, used as is)
    only MODIS observed      -> harmonised = ML conversion x coverage-gap factor x nominal
    Returns dict: h_cnt, h_frp (harmonised), c_cnt, c_frp (MODIS converted, only where MODIS detected), n (rows).
    """
    art_c, art_f = models or load_models()
    X, y_cnt, y_frp, _ = add_model_inputs(t)
    mc, mf = art_c["model"], art_f["model"]
    nominal = C.NOMINAL_VIIRS                      # config is the single source of truth (1.0 = one SNPP detection)
    n = len(t)
    has_m = t["m_cnt_raw"].to_numpy() > 0
    lat, _ = cell_to_latlon(t["cell"].to_numpy().astype(np.int64))
    conv_c = np.zeros(n, dtype=np.float32)
    conv_f = np.zeros(n, dtype=np.float32)
    idx = np.nonzero(has_m)[0]
    for i in range(0, len(idx), 500_000):
        sel = idx[i:i + 500_000]
        conv_c[sel] = mc.predict(X[sel]) * coverage_factor(lat[sel], art_c["coverage"])
        conv_f[sel] = mf.predict(X[sel]) * coverage_factor(lat[sel], art_f["coverage"])
    viirs_era = t["n_v"].to_numpy() > 0

    def fuse(conv, obs):
        return (np.where(viirs_era, obs, conv) * nominal).astype(np.float32)

    return {"h_cnt": fuse(conv_c, y_cnt), "h_frp": fuse(conv_f, y_frp),
            "c_cnt": (conv_c * nominal).astype(np.float32), "c_frp": (conv_f * nominal).astype(np.float32),
            "nominal": nominal}
