"""Live early warning: keeps a rolling window of NASA FIRMS near-real-time detections, harmonised to the VIIRS scale, and the
7-day ML forecast computed from it. Refreshes itself in a background thread while the app runs.

States (`status`):  disabled (no key / switched off) | loading | updating | ok | stale (last refresh failed, older data kept) | error
Everything else in the backend only calls snapshot(), aoi_live(aoi) and risk_arrays().
"""
import threading
import time
import traceback
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone

import numpy as np

import config as cfg
from ml import live as mllive
from ml.firms_api import FirmsClient, FirmsError, FirmsKeyError
from services.data_store import store

K = cfg.THRESHOLD_SCALE


def _f(x, nd=1):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


class LiveService:
    def __init__(self):
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.thread = None
        self.status = "disabled" if not (cfg.LIVE_ENABLED and cfg.FIRMS_MAP_KEY) else "loading"
        self.message = ("Live data is switched off (LIVE_ENABLED=0)." if not cfg.LIVE_ENABLED else
                        "No FIRMS_MAP_KEY configured - add it to .env to enable live early warning." if not cfg.FIRMS_MAP_KEY else "")
        self.live = None            # result of ml.live.build_live
        self.fetched_at = None
        self.errors = {}
        self.progress = ""
        self._mask_cache = OrderedDict()
        self.client_factory = FirmsClient      # tests replace this with a mock

    # ------------------------------------------------------------------ lifecycle
    @property
    def enabled(self):
        return bool(cfg.LIVE_ENABLED and cfg.FIRMS_MAP_KEY)

    def start(self):
        if not self.enabled or self.thread is not None:
            return
        self.thread = threading.Thread(target=self._loop, name="live-refresh", daemon=True)
        self.thread.start()

    def refresh_now(self):
        if self.enabled:
            self.wake.set()
        return self.snapshot()

    def _loop(self):
        self._load_cached()
        delay = self._seconds_until_due()      # a fresh cache (e.g. after a restart/redeploy) is not downloaded again
        while True:
            if delay > 0:
                self.wake.wait(timeout=delay)
                self.wake.clear()
            self.refresh_once()
            delay = cfg.LIVE_REFRESH_MINUTES * 60

    def _seconds_until_due(self):
        with self.lock:
            fetched, have = self.fetched_at, self.live is not None
        if not (fetched and have):
            return 0
        try:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(fetched)).total_seconds()
        except ValueError:
            return 0
        return max(0, cfg.LIVE_REFRESH_MINUTES * 60 - age)

    def _load_cached(self):
        """Show the last cached window immediately (before the first network round trip finishes)."""
        try:
            cache, st = mllive.load_cache()
            if len(cache["day"]) and st.get("fetched_at"):
                today = date.fromisoformat(st.get("today", mllive.utc_today().isoformat()))
                built = mllive.build_live(cache, today=today)
                with self.lock:
                    self.live, self.fetched_at, self.errors = built, st["fetched_at"], st.get("errors", {})
                    self._mask_cache.clear()
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(st["fetched_at"])).total_seconds()
                    if age < cfg.LIVE_REFRESH_MINUTES * 60 and not self.errors:
                        self.status, self.message = "ok", ""
                    else:
                        self.status, self.message = "stale", "Showing the cached window while the refresh runs."
        except Exception:
            traceback.print_exc()

    def refresh_once(self, client=None):
        """One download + harmonise + forecast cycle (synchronous; the background loop and the tests call this)."""
        with self.lock:
            if self.status != "stale" or self.live is None:
                self.status = "loading" if self.live is None else "updating"
        try:
            client = client or self.client_factory()
            cache, st = mllive.refresh(client, progress=self._set_progress)
            built = mllive.build_live(cache, today=mllive.utc_today())
            with self.lock:
                self.live, self.fetched_at, self.errors = built, st["fetched_at"], st.get("errors", {})
                self._mask_cache.clear()
                self.progress = ""
                if st.get("errors"):
                    self.status, self.message = "stale", "Some FIRMS sources failed in the last refresh: " + "; ".join(
                        f"{k}: {v}" for k, v in st["errors"].items())
                else:
                    self.status, self.message = "ok", ""
        except FirmsKeyError as e:
            with self.lock:
                self.status, self.message = "error", str(e)
        except Exception as e:                       # network down, FIRMS outage, ...: keep whatever we had
            traceback.print_exc()
            with self.lock:
                self.status = "stale" if self.live is not None else "error"
                self.message = f"Live refresh failed ({type(e).__name__}: {e}). Retrying in {cfg.LIVE_REFRESH_MINUTES} min."

    def _set_progress(self, msg):
        with self.lock:
            self.progress = msg

    # ------------------------------------------------------------------ read side
    def snapshot(self):
        with self.lock:
            lv = self.live
            out = {"enabled": self.enabled, "status": self.status, "message": self.message,
                   "refresh_minutes": cfg.LIVE_REFRESH_MINUTES, "fetched_at": self.fetched_at, "progress": self.progress,
                   "available": bool(lv and lv.get("risk") is not None), "errors": self.errors}
            if lv:
                out.update({"as_of": str(lv["as_of"]), "window": {"start": str(lv["days"][0]), "end": str(lv["days"][-1])},
                            "valid_from": str(lv["as_of"] + timedelta(days=1)), "valid_to": str(lv["as_of"] + timedelta(days=7)),
                            "cell_days": 0 if lv["rows"] is None else int(len(lv["rows"]["day"]))})
                if self.fetched_at:
                    age = datetime.now(timezone.utc) - datetime.fromisoformat(self.fetched_at)
                    out["age_minutes"] = int(age.total_seconds() // 60)
            return out

    def risk_arrays(self):
        """(arrays dict, as_of date) of the live 1 deg forecast, or (None, None)."""
        with self.lock:
            lv = self.live
            if lv and lv.get("risk") is not None:
                return lv["risk"], lv["as_of"]
        return None, None

    def _cell_mask(self, aoi, rows):
        k = aoi.key()
        if k in self._mask_cache:
            return self._mask_cache[k]
        cells, inv = np.unique(rows["cell"], return_inverse=True)
        lat = (-90.0 + ((cells // cfg.N_LON) + 0.5) * cfg.CELL_DEG).astype(np.float32)
        lon = (-180.0 + ((cells % cfg.N_LON) + 0.5) * cfg.CELL_DEG).astype(np.float32)
        m = aoi.mask(lat, lon)[inv]
        self._mask_cache[k] = m
        if len(self._mask_cache) > 24:
            self._mask_cache.popitem(last=False)
        return m

    def aoi_live(self, aoi, archive_h=None):
        """Live status for one area: last 35 days, week-over-week, ML 7-day forecast, comparison with the archive, alert text.

        archive_h: the AOI's archive daily harmonised series (numpy, may be None) used for the same-season percentile.
        """
        from services import risk_service
        snap = self.snapshot()
        with self.lock:
            lv = self.live
        if lv is None or lv.get("risk") is None:
            return {**snap, "available": False}
        days, W = lv["days"], len(lv["days"])
        rows = lv["rows"]
        h = np.zeros(W)
        frp = np.zeros(W)
        v = np.zeros(W)
        mo = np.zeros(W)
        if rows is not None and len(rows["day"]):
            m = self._cell_mask(aoi, rows)
            d = rows["day"][m]
            h = np.bincount(d, weights=rows["h_cnt"][m].astype(np.float64), minlength=W)[:W]
            frp = np.bincount(d, weights=rows["h_frp"][m].astype(np.float64), minlength=W)[:W]
            v = np.bincount(d, weights=rows["v_cnt"][m].astype(np.float64), minlength=W)[:W]
            mo = np.bincount(d, weights=rows["m_cnt"][m].astype(np.float64), minlength=W)[:W]
        a = days.index(lv["as_of"])
        today = days[-1]
        daily = [{"date": str(days[i]), "harmonized": _f(h[i]), "frp": _f(frp[i], 0), "viirs": _f(v[i], 0), "modis": _f(mo[i], 0),
                  "partial": bool(days[i] >= mllive.utc_today()), "n_viirs_sats": int(lv["n_v_day"][i])} for i in range(W)]
        last7, prev7 = float(h[a - 6:a + 1].sum()), float(h[a - 13:a - 6].sum())
        wow = 100.0 * (last7 - prev7) / max(prev7, 3.5 * K)
        outlook = risk_service.outlook_for_aoi(aoi, source="live")

        vs = None
        if archive_h is not None and len(archive_h) > 60:
            tm7 = np.convolve(archive_h, np.ones(7) / 7.0, mode="valid")
            arch_dates = np.array([store.date_of(i + 6).timetuple().tm_yday for i in range(len(tm7))])
            doy = lv["as_of"].timetuple().tm_yday
            dd = np.abs(arch_dates - doy)
            same = tm7[np.minimum(dd, 365 - dd) <= 30]
            if len(same) >= 20 and last7 / 7.0 >= 0:
                vs = {"percentile": _f(100.0 * float((same <= last7 / 7.0).mean()), 0), "n_days": int(len(same)),
                      "p50": _f(np.percentile(same, 50)), "p90": _f(np.percentile(same, 90))}

        lvl = int(outlook.get("level", 0)) if outlook.get("available") else 0
        reasons = []
        if outlook.get("available") and outlook.get("surge_cells", 0) > 0:
            reasons.append(f"{outlook['surge_cells']} 1° cell(s) forecast to reach at least 2x their typical week")
        if prev7 >= 3.5 * K and wow >= 50:
            reasons.append(f"Detections are up {wow:.0f}% on the previous week")
        if vs and vs["percentile"] is not None and vs["percentile"] >= 90:
            reasons.append("Highest 10% of the same season in the archive record")
            lvl = max(lvl, 2)
        label = risk_service.LABELS[lvl]
        if outlook.get("available") and outlook.get("cells", 0):
            headline = (f"{label}: about {outlook['forecast_7d']:,.0f} VIIRS-equivalent detections expected "
                        f"{outlook['valid_from']} to {outlook['valid_to']} vs {outlook['weekly_baseline']:,.0f} in a typical week.")
        else:
            headline = "No active fire cells in this area during the last 4 weeks."
        return {
            **snap, "available": True, "level": lvl, "label": label, "headline": headline, "reasons": reasons,
            "today": str(today), "daily": daily,
            "last_day": _f(h[a]), "last_7d": _f(last7), "prev_7d": _f(prev7), "week_over_week_pct": _f(wow, 0),
            "mean_7d_per_day": _f(last7 / 7.0), "frp_7d_mw": _f(frp[a - 6:a + 1].sum(), 0),
            "viirs_satellites_reporting": int(lv["n_v_day"][a]), "vs_archive": vs, "forecast": outlook,
        }


live = LiveService()
