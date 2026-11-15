"""In-memory store for the harmonised cell-day table (loaded once at start-up).

Rows are sorted by (day, cell), so a date window is a contiguous slice found with searchsorted.
"""
import json
import threading
from datetime import date, timedelta

import numpy as np

import config as cfg


class DataStore:
    def __init__(self):
        self._lock = threading.Lock()
        self.loaded = False

    # ------------------------------------------------------------------ load
    def load(self):
        with self._lock:
            if self.loaded:
                return self
            if not cfg.HARM_FILE.exists():
                raise FileNotFoundError(
                    f"{cfg.HARM_FILE} not found. Run the ML pipeline first:  python -m ml.run_pipeline")
            d = np.load(cfg.HARM_FILE)
            self.day = d["day"].astype(np.int32)
            self.cell = d["cell"].astype(np.int32)
            self.m_cnt = d["m_cnt"].astype(np.float32)
            self.m_frp = d["m_frp"]
            self.v_cnt = d["v_cnt"].astype(np.float32)
            self.v_frp = d["v_frp"]
            self.h_cnt = d["h_cnt"]
            self.h_frp = d["h_frp"]
            # MODIS converted to the VIIRS scale (only where MODIS detected something); absent in older tables
            self.c_cnt = d["c_cnt"] if "c_cnt" in d.files else np.zeros_like(self.h_cnt)
            self.c_frp = d["c_frp"] if "c_frp" in d.files else np.zeros_like(self.h_frp)
            self.n_m_day = d["n_m_day"]
            self.n_v_day = d["n_v_day"]
            self.epoch = date.fromisoformat(str(d["epoch"]))
            self.n_days = int(self.day.max()) + 1
            self.ilat = (self.cell // cfg.N_LON).astype(np.int16)
            self.ilon = (self.cell % cfg.N_LON).astype(np.int16)
            self.lat_c = (-90.0 + (self.ilat + 0.5) * cfg.CELL_DEG).astype(np.float32)
            self.lon_c = (-180.0 + (self.ilon + 0.5) * cfg.CELL_DEG).astype(np.float32)
            # unique cells (for fast AOI membership tests) and row -> unique-cell index
            self.uniq_cell, inv = np.unique(self.cell, return_inverse=True)
            self.cell_inv = inv.astype(np.int32)
            u_lat = self.uniq_cell // cfg.N_LON
            u_lon = self.uniq_cell % cfg.N_LON
            self.uniq_lat = (-90.0 + (u_lat + 0.5) * cfg.CELL_DEG).astype(np.float32)
            self.uniq_lon = (-180.0 + (u_lon + 0.5) * cfg.CELL_DEG).astype(np.float32)
            # day -> first row (rows sorted by day)
            self.day_ptr = np.searchsorted(self.day, np.arange(self.n_days + 1), side="left")
            self.metrics = json.loads(cfg.METRICS_FILE.read_text()) if cfg.METRICS_FILE.exists() else {}
            self.risk = None
            if cfg.RISK_FILE.exists():
                r = np.load(cfg.RISK_FILE)
                self.risk = {k: r[k] for k in r.files}
            self.loaded = True
            return self

    # ------------------------------------------------------------------ dates
    def date_of(self, day_idx):
        return self.epoch + timedelta(days=int(day_idx))

    def idx_of(self, iso):
        return (date.fromisoformat(iso) - self.epoch).days

    @property
    def start_date(self):
        return self.date_of(0)

    @property
    def end_date(self):
        return self.date_of(self.n_days - 1)

    def clamp_range(self, start, end):
        """Return (d0, d1) inclusive day indices clamped to the available record."""
        d0 = self.idx_of(start) if start else 0
        d1 = self.idx_of(end) if end else self.n_days - 1
        d0 = max(0, min(d0, self.n_days - 1))
        d1 = max(0, min(d1, self.n_days - 1))
        if d1 < d0:
            raise ValueError("end date is before start date")
        return d0, d1

    def row_slice(self, d0, d1):
        return slice(int(self.day_ptr[d0]), int(self.day_ptr[d1 + 1]))


store = DataStore()
