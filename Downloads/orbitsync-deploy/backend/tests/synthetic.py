"""Synthetic FIRMS-like detections + a mock FirmsClient, so the download -> aggregate -> train -> harmonise -> forecast
chain can be tested end to end without network access or the 46 M-row archives."""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ml import config as C

GROUP_OF_SOURCE = {"MODIS_SP": "modis", "MODIS_NRT": "modis", "VIIRS_SNPP_SP": "snpp", "VIIRS_SNPP_NRT": "snpp"}


def make_world(start, end, viirs_start, n_cells=40, seed=1, scale=1.0):
    """Detections for `start`..`end`. MODIS (Terra+Aqua) always; VIIRS SNPP from viirs_start.
    True fire activity S per cell-day drives both sensors (MODIS ~0.3 S, VIIRS-SNPP ~3 S)."""
    rng = np.random.default_rng(seed)
    n_days = (end - start).days + 1
    ilat = rng.integers(400, 560, n_cells)          # lat -10 .. +50
    ilon = rng.integers(800, 1000, n_cells)         # lon  20 .. 70
    lam = rng.lognormal(0.6, 0.8, n_cells) * scale
    phase = rng.uniform(0, 2 * np.pi, n_cells)
    frames = []
    for di in range(n_days):
        d = start + timedelta(days=di)
        season = 1.0 + 0.8 * np.sin(2 * np.pi * d.timetuple().tm_yday / 365.0 + phase)
        S = rng.gamma(1.5, lam * season / 1.5)
        specs = [("modis", "Terra", 0.3), ("modis", "Aqua", 0.3)]
        if d >= viirs_start:
            specs.append(("snpp", "N", 3.0))
        for group, sat, k in specs:
            cnt = rng.poisson(k * S)
            tot = int(cnt.sum())
            if tot == 0:
                continue
            c = np.repeat(np.arange(n_cells), cnt)
            conf = (np.full(tot, 80) if group == "modis" else np.full(tot, "n"))
            frames.append(pd.DataFrame({
                "latitude": -90 + (ilat[c] + rng.random(tot)) * C.CELL_DEG, "longitude": -180 + (ilon[c] + rng.random(tot)) * C.CELL_DEG,
                "acq_date": d.isoformat(), "satellite": sat, "confidence": conf.astype(str),
                "frp": rng.exponential(12.0, tot).round(1), "daynight": "D", "group": group}))
    return pd.concat(frames, ignore_index=True)


class MockClient:
    """Drop-in for ml.firms_api.FirmsClient.area/availability; counts the requests it served."""

    def __init__(self, world, avail=None):
        self.world = world
        self._avail = avail or {}
        self.calls = []

    def availability(self):
        return self._avail

    def key_status(self):
        return None

    def area(self, source, start, days=5, bbox="world"):
        assert 1 <= days <= 5
        self.calls.append((source, start, days))
        g = GROUP_OF_SOURCE[source]
        lo, hi = start.isoformat(), (start + timedelta(days=days - 1)).isoformat()
        w = self.world
        m = (w["group"] == g) & (w["acq_date"] >= lo) & (w["acq_date"] <= hi)
        return w.loc[m].drop(columns="group").reset_index(drop=True)


import contextlib
import tempfile
from pathlib import Path


@contextlib.contextmanager
def temp_pipeline_paths(only_live=False):
    """Point every pipeline artefact (aggregates, models, live cache) at a temp folder, restore afterwards.
    only_live=True redirects just the live cache and keeps the shipped trained models."""
    from ml import live as mllive
    names = ["PROC_DIR", "PARTS_DIR", "MODEL_DIR", "LIVE_DIR", "AGG_FILE", "HARM_FILE", "METRICS_FILE", "RISK_FILE",
             "HARM_MODEL_COUNT", "HARM_MODEL_FRP", "RISK_MODEL"]
    old = {n: getattr(C, n) for n in names}
    old_live = (mllive.CACHE_FILE, mllive.STATE_FILE)
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        if only_live:
            C.LIVE_DIR = t / "live"
            mllive.CACHE_FILE, mllive.STATE_FILE = C.LIVE_DIR / "live_platform_cellday.npz", C.LIVE_DIR / "live_state.json"
            try:
                yield t
            finally:
                for n, v in old.items():
                    setattr(C, n, v)
                mllive.CACHE_FILE, mllive.STATE_FILE = old_live
            return
        C.PROC_DIR, C.MODEL_DIR, C.LIVE_DIR = t / "processed", t / "models", t / "live"
        C.PARTS_DIR = C.PROC_DIR / "firms_parts"
        C.AGG_FILE, C.HARM_FILE = C.PROC_DIR / "platform_cellday.npz", C.PROC_DIR / "harmonized_cellday.npz"
        C.METRICS_FILE, C.RISK_FILE = C.PROC_DIR / "model_metrics.json", C.PROC_DIR / "risk_latest.npz"
        C.HARM_MODEL_COUNT, C.HARM_MODEL_FRP, C.RISK_MODEL = C.MODEL_DIR / "hc.joblib", C.MODEL_DIR / "hf.joblib", C.MODEL_DIR / "risk.joblib"
        C.PROC_DIR.mkdir(parents=True)
        C.MODEL_DIR.mkdir()
        mllive.CACHE_FILE, mllive.STATE_FILE = C.LIVE_DIR / "live_platform_cellday.npz", C.LIVE_DIR / "live_state.json"
        try:
            yield t
        finally:
            for n, v in old.items():
                setattr(C, n, v)
            mllive.CACHE_FILE, mllive.STATE_FILE = old_live
