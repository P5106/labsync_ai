"""Thin client for the NASA FIRMS web services (area API + data availability), used by the historical download
(ml/s0_fetch_firms.py) and by the live early warning (ml/live.py).

    GET /api/area/csv/{MAP_KEY}/{SOURCE}/{west,south,east,north|world}/{DAY_RANGE}/{YYYY-MM-DD}   (DAY_RANGE 1..5)
    GET /api/data_availability/csv/{MAP_KEY}/ALL

Sources: MODIS_SP / MODIS_NRT, VIIRS_SNPP_SP / _NRT (SP = standard processing,
the reviewed archive, available with a lag of a few months; NRT = near-real-time, ~3 h latency).

The key is only ever placed in the request URL and is scrubbed from every error message.
"""
import io
import time
from datetime import date, timedelta

import pandas as pd
import requests

from ml import config as C

# platform group -> (standard-processing source, near-real-time source, forced platform id or None = read the column)
GROUPS = {
    "modis": ("MODIS_SP", "MODIS_NRT", None),
    "snpp": ("VIIRS_SNPP_SP", "VIIRS_SNPP_NRT", 2),
}
NRT_SOURCES = {g: v[1] for g, v in GROUPS.items()}
FORCED_PLATFORM = {v[0]: v[2] for v in GROUPS.values()} | {v[1]: v[2] for v in GROUPS.values()}

DTYPES = {"confidence": str, "acq_date": str, "satellite": str, "daynight": str, "acq_time": str}


class FirmsError(RuntimeError):
    pass


class FirmsKeyError(FirmsError):
    pass


class FirmsClient:
    def __init__(self, key=None, session=None, min_interval=0.35, max_retries=4, timeout=120, sleep=time.sleep):
        self.key = (key if key is not None else C.FIRMS_MAP_KEY).strip()
        if not self.key:
            raise FirmsKeyError("FIRMS_MAP_KEY is not set. Put it in .env (FIRMS_MAP_KEY=...) or the environment.")
        self.session = session or requests.Session()
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._sleep = sleep
        self._last = 0.0

    # ---------------------------------------------------------------- plumbing
    def _scrub(self, text):
        return str(text).replace(self.key, "<MAP_KEY>")

    def _get_text(self, url):
        last = None
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.time()
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                last = self._scrub(e)
                self._sleep(min(60, 2 ** attempt * 3))
                continue
            text = r.text or ""
            low = text[:300].lower()
            if r.status_code == 429 or "exceed" in low or "too many" in low or "transaction limit" in low:
                last = "rate limit reached"
                self._sleep(65)                       # the limit is per 10-minute window
                continue
            if r.status_code in (401, 403) or "invalid map_key" in low or "invalid api key" in low:
                raise FirmsKeyError("FIRMS rejected the MAP_KEY (invalid or not activated).")
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                self._sleep(min(60, 2 ** attempt * 3))
                continue
            if r.status_code >= 400:
                raise FirmsError(f"HTTP {r.status_code}: {self._scrub(text[:200])}")
            return text
        raise FirmsError(f"FIRMS request failed after {self.max_retries} attempts ({last})")

    # ---------------------------------------------------------------- endpoints
    def area(self, source, start, days=C.FIRMS_MAX_DAYS, bbox="world"):
        """Detections for start .. start+days-1 as a DataFrame (empty if none)."""
        days = max(1, min(int(days), C.FIRMS_MAX_DAYS))
        area = bbox if isinstance(bbox, str) else ",".join(str(x) for x in bbox)
        url = f"{C.FIRMS_BASE}/api/area/csv/{self.key}/{source}/{area}/{days}/{start.isoformat()}"
        text = self._get_text(url)
        return parse_area_csv(text, source)

    def availability(self):
        """{source: {"min": date, "max": date}}; {} if the endpoint cannot be read (callers then fall back)."""
        try:
            text = self._get_text(f"{C.FIRMS_BASE}/api/data_availability/csv/{self.key}/ALL")
            return parse_availability(text)
        except FirmsKeyError:
            raise
        except Exception:
            return {}

    def key_status(self):
        """Remaining transaction budget (best effort, None if the status endpoint is unavailable)."""
        try:
            r = self.session.get(f"{C.FIRMS_BASE}/mapserver/mapkey_status/", params={"MAP_KEY": self.key}, timeout=30)
            return r.json()
        except Exception:
            return None


# -------------------------------------------------------------------- parsing
def parse_area_csv(text, source=""):
    text = (text or "").strip()
    if not text:
        return pd.DataFrame()
    if not text.lower().startswith("latitude"):
        raise FirmsError(f"unexpected FIRMS answer for {source}: {text[:160]!r}")
    return pd.read_csv(io.StringIO(text), dtype=DTYPES)


def _to_date(x):
    return pd.Timestamp(x).date()


def parse_availability(text):
    """Accepts both layouts FIRMS has used: (data_id|sensor, min_date, max_date) or one row per (sensor, date, sp, nrt)."""
    df = pd.read_csv(io.StringIO(text.strip()))
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = cols.get("data_id") or cols.get("sensor") or cols.get("source")
    out = {}
    if id_col and "min_date" in cols and "max_date" in cols:
        for _, r in df.iterrows():
            out[str(r[id_col])] = {"min": _to_date(r[cols["min_date"]]), "max": _to_date(r[cols["max_date"]])}
    elif id_col and "date" in cols:
        for _, r in df.iterrows():
            for kind in ("sp", "nrt"):
                if kind in cols and str(r[cols[kind]]).lower() == "true":
                    name = str(r[id_col])
                    name = name if name.upper().endswith(("_SP", "_NRT")) else f"{name}_{kind.upper()}"
                    d = _to_date(r[cols["date"]])
                    cur = out.setdefault(name, {"min": d, "max": d})
                    cur["min"], cur["max"] = min(cur["min"], d), max(cur["max"], d)
    return out


# -------------------------------------------------------------------- planning
def source_for(group, day, avail, today=None):
    """Which FIRMS source serves `day` for a platform group: standard processing if it covers the day, else NRT, else None."""
    sp, nrt, _ = GROUPS[group]
    today = today or date.today()
    if avail:
        for name in (sp, nrt):
            a = avail.get(name)
            if a and a["min"] <= day <= a["max"]:
                return name
        return None
    # availability unknown: SP lags ~3 months behind real time
    if day < C.GROUP_START_FALLBACK[group]:
        return None
    if day <= today - timedelta(days=120):
        return sp
    return nrt


def chunk_month(group, year, month, avail, last_day, today=None):
    """Split one calendar month into <=5-day API requests -> [(start_date, n_days, source), ...] (days past `last_day` are skipped)."""
    first = date(year, month, 1)
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    end = min(nxt - timedelta(days=1), last_day)
    chunks, d = [], first
    while d <= end:
        src = source_for(group, d, avail, today)
        n = 1
        while n < C.FIRMS_MAX_DAYS and d + timedelta(days=n) <= end and source_for(group, d + timedelta(days=n), avail, today) == src:
            n += 1
        if src is not None:
            chunks.append((d, n, src))
        d += timedelta(days=n)
    return chunks
