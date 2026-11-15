"""Live use of the trained harmonizer: MODIS statistics -> VIIRS-equivalent (Harmonization Lab)."""
import threading

import joblib
import numpy as np

import config as cfg
from ml.coverage import coverage_factor
from ml.features import make_features
from ml.model_defs import CalibratedLogModel  # noqa: F401  (needed for unpickling)
from services.data_store import store

_models = {}
_lock = threading.Lock()


def _load():
    with _lock:
        if not _models:
            _models["cnt"] = joblib.load(cfg.HARM_MODEL_COUNT)
            _models["frp"] = joblib.load(cfg.HARM_MODEL_FRP)
    return _models


def _num(d, key, default=None, lo=0.0, hi=None):
    v = d.get(key, default)
    if v is None:
        raise ValueError(f"{key} is required")
    v = float(v)
    if not np.isfinite(v) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"{key} out of range")
    return v


def predict(body):
    mods = _load()
    m_cnt = _num(body, "modis_count")
    m_frp = _num(body, "modis_frp")
    n_plat = int(_num(body, "modis_platforms", 2, 1, 2))
    lat = _num(body, "lat", 0.0, -90, 90)
    if m_cnt < 1:
        raise ValueError("modis_count must be >= 1: the model converts cells where MODIS detected fire "
                         "(cells MODIS missed are covered by the coverage factor)")
    pp_cnt, pp_frp = m_cnt / n_plat, m_frp / n_plat
    X = make_features([pp_cnt], [pp_frp], [n_plat], [lat])
    nominal = cfg.NOMINAL_VIIRS
    ml_cnt = float(mods["cnt"]["model"].predict(X)[0]) * nominal
    ml_frp = float(mods["frp"]["model"].predict(X)[0]) * nominal
    cf_c = float(coverage_factor([lat], mods["cnt"]["coverage"])[0])
    cf_f = float(coverage_factor([lat], mods["frp"]["coverage"])[0])
    sr = store.metrics.get("harmonizer", {}).get("sensor_ratio", {})
    k_c, k_f = sr.get("global_scale_cnt", 5.0), sr.get("global_scale_frp", 1.5)
    pl = sr.get("powerlaw_count", {"a": 0.0, "b": 1.0})
    return {
        "input": {"modis_count": m_cnt, "modis_frp": m_frp, "modis_platforms": n_plat, "lat": lat},
        # expectation for THIS cell-day (what VIIRS would report where MODIS detected fire)
        "viirs_equivalent": {"count": round(ml_cnt, 2), "frp_mw": round(ml_frp, 1)},
        # per-cell average once cells MODIS missed (but VIIRS sees) are accounted for - the factor used when summing regions
        "coverage_factor": {"count": round(cf_c, 2), "frp": round(cf_f, 2)},
        "viirs_equivalent_with_coverage": {"count": round(ml_cnt * cf_c, 2), "frp_mw": round(ml_frp * cf_f, 1)},
        "baselines": {
            "global_scale": {"count": round(pp_cnt * k_c * nominal, 2), "frp_mw": round(pp_frp * k_f * nominal, 1)},
            "power_law": {"count": round(float(np.expm1(pl["a"] + pl["b"] * np.log1p(pp_cnt))) * nominal, 2)},
        },
        "ratio_viirs_eq_over_raw_modis": round(ml_cnt / m_cnt, 2) if m_cnt > 0 else None,
    }
