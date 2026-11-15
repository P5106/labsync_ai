"""Daily time series for an AOI over the WHOLE record (baselines need the full history)."""
from collections import OrderedDict

import numpy as np

from services.data_store import store

_CACHE = OrderedDict()
_CACHE_MAX = 48


_CELL_CACHE = OrderedDict()


def cell_mask(aoi):
    """Boolean per UNIQUE cell of the table: is the cell inside the AOI? (cached - polygon tests are the slow part)"""
    k = aoi.key()
    if k in _CELL_CACHE:
        _CELL_CACHE.move_to_end(k)
        return _CELL_CACHE[k]
    m = aoi.mask(store.uniq_lat, store.uniq_lon)
    _CELL_CACHE[k] = m
    if len(_CELL_CACHE) > _CACHE_MAX:
        _CELL_CACHE.popitem(last=False)
    return m


def aoi_rows(aoi, d0=0, d1=None):
    """Indices (into the store arrays) of rows inside the AOI for days d0..d1."""
    d1 = store.n_days - 1 if d1 is None else d1
    sl = store.row_slice(d0, d1)
    m = cell_mask(aoi)[store.cell_inv[sl]]
    return np.nonzero(m)[0] + sl.start


def aoi_daily(aoi):
    """dict of float64 arrays (length n_days): m_cnt, v_cnt, h_cnt, h_frp, m_frp, v_frp, c_cnt, c_frp, cells."""
    k = aoi.key()
    if k in _CACHE:
        _CACHE.move_to_end(k)
        return _CACHE[k]
    rows = aoi_rows(aoi)
    n = store.n_days
    day = store.day[rows]
    out = {}
    for name in ("m_cnt", "v_cnt", "h_cnt", "h_frp", "m_frp", "v_frp", "c_cnt", "c_frp"):
        out[name] = np.bincount(day, weights=getattr(store, name)[rows].astype(np.float64), minlength=n)[:n]
    out["cells"] = np.bincount(day, minlength=n)[:n].astype(np.float64)
    out["n_rows"] = int(len(rows))
    _CACHE[k] = out
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out
