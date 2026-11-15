"""Feature engineering shared by training (s2), harmonisation (s3) and the live API (/api/harmonize/predict).

KEEPING THIS IN ONE FILE GUARANTEES TRAIN-TIME AND SERVE-TIME FEATURES MATCH.

Note: no day-of-year feature on purpose - the sensor mapping should not depend on the calendar, and a
seasonal feature fails on months/years absent from training.

Concept
-------
VIIRS is the REFERENCE sensor (375 m, sees small fires); MODIS (1 km) is converted to it. We learn a mapping
    MODIS cell-day statistics  ->  expected VIIRS cell-day statistics
using every cell-day where both sensor families were observing. The result is a "VIIRS-equivalent" record that can be
extended backwards through MODIS-only periods (2000-2011) and compared across the whole archive.

Only statistics that exist in the stored cell-day table are used as inputs (count, summed FRP, number of MODIS
satellites, latitude).
"""
import numpy as np
import pandas as pd

from ml import config as C

# Column order used by the model - never reorder without retraining.
FEATURE_NAMES = [
    "log_m_cnt",       # log1p(MODIS hotspot count per active platform)
    "log_m_frp",       # log1p(MODIS FRP sum per active platform)
    "m_mean_frp",      # mean FRP per MODIS hotspot (fire intensity)
    "log_m_n_plat",    # number of MODIS platforms observing that day (constellation size)
    "abs_lat",
    "lat",
]


def cell_to_latlon(cell):
    """Cell centre latitude / longitude for the 0.25 deg grid."""
    ilat = cell // C.N_LON
    ilon = cell % C.N_LON
    lat = -90.0 + (ilat + 0.5) * C.CELL_DEG
    lon = -180.0 + (ilon + 0.5) * C.CELL_DEG
    return lat, lon


def make_features(m_cnt, m_frp, m_nplat, lat):
    """Vectorised feature matrix (float32, shape [n, len(FEATURE_NAMES)]).

    m_cnt / m_frp are already normalised PER ACTIVE PLATFORM so the model is independent of how many
    MODIS satellites were flying (Terra + Aqua until Aqua is retired, Terra only afterwards).
    """
    m_cnt = np.asarray(m_cnt, dtype=np.float64)
    m_frp = np.asarray(m_frp, dtype=np.float64)
    safe = np.maximum(m_cnt, 1e-9)
    X = np.column_stack([
        np.log1p(m_cnt),
        np.log1p(m_frp),
        np.where(m_cnt > 0, m_frp / safe, 0.0),
        np.log1p(np.asarray(m_nplat, dtype=np.float64)),
        np.abs(np.asarray(lat, dtype=np.float64)),
        np.asarray(lat, dtype=np.float64),
    ])
    return X.astype(np.float32)


def family_table(d, ids, n_days):
    """Aggregate platform-level cell-days into one row per (day, cell) for a sensor family.

    d: dict of arrays from platform_cellday.npz.  ids: list of platform ids in this family.
    Returns DataFrame indexed by key=day*CELL_SPAN+cell with per-platform-normalised cnt / frp.
    """
    span = C.N_LAT * C.N_LON
    m = np.isin(d["plat"], ids)
    day = d["day"][m].astype(np.int64)
    cell = d["cell"][m].astype(np.int64)
    key = day * span + cell
    df = pd.DataFrame({
        "key": key,
        "plat": d["plat"][m],
        "cnt": d["cnt"][m].astype(np.float64),
        "frp": d["frp_sum"][m].astype(np.float64),
        "frp_max": d["frp_max"][m].astype(np.float64),
        "night": d["night_cnt"][m].astype(np.float64),
        "hi": d["hiconf_cnt"][m].astype(np.float64),
        "day": day,
    })
    # which platforms were observing on each day (>=1 detection anywhere on the globe that day)
    active = df.groupby("day")["plat"].nunique()
    n_plat = np.zeros(n_days, dtype=np.float64)
    n_plat[active.index.to_numpy()] = active.to_numpy()
    g = df.groupby("key", sort=True)
    out = pd.DataFrame({
        "cnt_raw": g["cnt"].sum(),
        "frp_raw": g["frp"].sum(),
        "frp_max": g["frp_max"].max(),
        "night": g["night"].sum(),
        "hi": g["hi"].sum(),
    })
    day_of_key = (out.index.to_numpy() // span).astype(np.int64)
    out["n_plat"] = n_plat[day_of_key]
    return out, n_plat
