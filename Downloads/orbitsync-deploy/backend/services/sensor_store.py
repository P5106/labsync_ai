"""Per-SATELLITE cell-day table (Terra, Aqua, Suomi NPP) - the original observation metadata.

The harmonised table served by data_store.py only knows two sensor families. This store keeps one row per
(satellite, day, 0.25 deg cell) as written by ml/s1_aggregate.py:
    cnt        detections that passed the quality filter (MODIS confidence >= 30, VIIRS not "low")
    frp_sum    summed fire radiative power (MW)          frp_max   strongest detection (MW)
    night_cnt  night-time detections                     hiconf_cnt high-confidence detections (MODIS >= 80, VIIRS "h")
    low_cnt    detections removed by the quality filter  (schema 2 only, else 0 = not recorded)
    tmin/tmax  earliest / latest acquisition, minutes after 00:00 UTC (schema 2 only, else -1 = not recorded)

CONFIDENCE (kept exactly as the satellites report it - the two scales are NOT interchangeable):
    MODIS  numeric 0-100, derived from radiance / contextual tests.   low < 30, nominal 30-79, high >= 80
    VIIRS  categorical l / n / h assigned by the VIIRS algorithm.     low, nominal, high
"Nominal" here = kept detections that are not high  (cnt - hiconf_cnt).
"""
import threading

import numpy as np

import config as cfg

# id -> metadata. Order = display order.
PLATFORMS = [
    {"id": 0, "key": "terra", "name": "Terra", "family": "MODIS", "res_m": 1000, "launch": 1999},
    {"id": 1, "key": "aqua", "name": "Aqua", "family": "MODIS", "res_m": 1000, "launch": 2002},
    {"id": 2, "key": "snpp", "name": "Suomi NPP", "family": "VIIRS", "res_m": 375, "launch": 2011},
]
BY_KEY = {p["key"]: p for p in PLATFORMS}
BY_ID = {p["id"]: p for p in PLATFORMS}
MODIS_IDS = [p["id"] for p in PLATFORMS if p["family"] == "MODIS"]
VIIRS_IDS = [p["id"] for p in PLATFORMS if p["family"] == "VIIRS"]

# selector id -> platform ids (None = the harmonised product, which is not a platform selection)
SENSOR_SELECTION = {"harmonized": None, "modis": MODIS_IDS, "viirs": VIIRS_IDS,
                    **{p["key"]: [p["id"]] for p in PLATFORMS}}
CONFIDENCE_LEVELS = ("all", "high", "nominal", "low")

CONFIDENCE_DEFINITIONS = {
    "MODIS": {"scale": "numeric 0-100 per pixel", "low": "0-29 (removed by the quality filter)", "nominal": "30-79", "high": "80-100"},
    "VIIRS": {"scale": "categorical l / n / h per pixel", "low": "l (removed by the quality filter)", "nominal": "n", "high": "h"},
    "note": ("The two confidence scales come from different algorithms and are not interchangeable: a MODIS 'high' (>= 80) "
             "and a VIIRS 'high' (h) are not the same level of certainty. They are shown side by side exactly as reported, "
             "never merged into one scale."),
}


class SensorStore:
    def __init__(self):
        self._lock = threading.Lock()
        self.loaded = False
        self.error = None

    def load(self):
        with self._lock:
            if self.loaded or self.error:
                return self
            try:
                from services.data_store import store
                f = cfg.ML.AGG_FILE
                if not f.exists():
                    raise FileNotFoundError(f"{f} not found (run the pipeline: python -m ml.s1_aggregate)")
                d = np.load(f, allow_pickle=False)
                if str(d["epoch"]) != str(store.epoch):
                    raise ValueError(f"epoch mismatch: platform table {d['epoch']} vs harmonised table {store.epoch}")
                day = d["day"].astype(np.int32)
                cell = d["cell"].astype(np.int32)
                order = np.lexsort((cell, day))                 # (day, cell) like the harmonised table -> date window = slice
                self.day = day[order]
                self.cell = cell[order]
                self.plat = d["plat"][order].astype(np.int8)
                self.cnt = d["cnt"][order].astype(np.int32)
                self.frp_sum = d["frp_sum"][order].astype(np.float32)
                self.frp_max = d["frp_max"][order].astype(np.float32)
                self.night = d["night_cnt"][order].astype(np.int32)
                self.hi = d["hiconf_cnt"][order].astype(np.int32)
                n = len(self.day)
                self.low = d["low_cnt"][order].astype(np.int32) if "low_cnt" in d.files else np.zeros(n, np.int32)
                self.tmin = d["tmin"][order].astype(np.int16) if "tmin" in d.files else np.full(n, -1, np.int16)
                self.tmax = d["tmax"][order].astype(np.int16) if "tmax" in d.files else np.full(n, -1, np.int16)
                del d, day, cell, order
                self.has_low = bool(self.low.any())
                self.has_time = bool((self.tmin >= 0).any())
                self.n_days = int(self.day.max()) + 1
                self.day_ptr = np.searchsorted(self.day, np.arange(self.n_days + 2), side="left")
                self.ilat = (self.cell // cfg.N_LON).astype(np.int16)
                self.ilon = (self.cell % cfg.N_LON).astype(np.int16)
                self.uniq_cell, inv = np.unique(self.cell, return_inverse=True)
                self.cell_inv = inv.astype(np.int32)
                ul, uo = self.uniq_cell // cfg.N_LON, self.uniq_cell % cfg.N_LON
                self.uniq_lat = (-90.0 + (ul + 0.5) * cfg.CELL_DEG).astype(np.float32)
                self.uniq_lon = (-180.0 + (uo + 0.5) * cfg.CELL_DEG).astype(np.float32)
                self.epoch = store.epoch
                self.loaded = True
                self._avail = self._compute_availability()
            except Exception as e:           # the app still works (harmonised views) without the per-satellite table
                self.error = str(e)
                print(f"[sensor_store] per-satellite table unavailable: {e}")
            return self

    # ------------------------------------------------------------------ helpers
    def row_slice(self, d0, d1):
        d1 = min(d1, self.n_days - 1)
        return slice(int(self.day_ptr[d0]), int(self.day_ptr[d1 + 1]))

    def availability(self):
        """Per satellite: does the loaded archive contain detections of it? (computed once at load)"""
        return self._avail if self.loaded else self._compute_availability()

    def _compute_availability(self):
        out = []
        for p in PLATFORMS:
            row = dict(p)
            if self.loaded:
                m = self.plat == p["id"]
                n = int(m.sum())
                row.update({"available": n > 0, "cell_days": n, "detections": int(self.cnt[m].sum()) if n else 0,
                            "first_day": str(self.epoch + _td(int(self.day[m].min()))) if n else None,
                            "last_day": str(self.epoch + _td(int(self.day[m].max()))) if n else None})
            else:
                row.update({"available": False, "cell_days": 0, "detections": 0, "first_day": None, "last_day": None})
            out.append(row)
        return out


def _td(n):
    from datetime import timedelta
    return timedelta(days=n)


def fmt_minute(m):
    m = int(m)
    return None if m < 0 else f"{m // 60:02d}:{m % 60:02d}"


def class_counts(sel_cnt, sel_hi, sel_low, level):
    """Detections of the chosen confidence class from a row subset's arrays (all numpy, same length)."""
    if level == "high":
        return sel_hi
    if level == "nominal":
        return sel_cnt - sel_hi
    if level == "low":
        return sel_low
    return sel_cnt


sensors = SensorStore()
