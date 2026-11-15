"""Live early warning core: pull the last ~5 weeks of near-real-time FIRMS detections, put them on the same VIIRS scale as the
archive, and forecast the next 7 days with the trained early-warning model.

    python -m ml.live            # fetch/refresh + print a global summary (needs FIRMS_MAP_KEY)

Used by backend/services/live_service.py (background refresh while the web app runs).

Pipeline for one refresh
  1. NRT sources (MODIS_NRT, VIIRS_SNPP_NRT), world, <=5-day requests. Only days that are
     missing from the cache, plus the last 3 days (late overpasses / partial days), are downloaded.
  2. Same quality filters + 0.25 deg aggregation as the archive (ml.s1_aggregate.reduce_chunk).
  3. Same harmonisation as the archive (ml.harmonize_core): SNPP observed -> SNPP value (nominal = 1).
  4. 1 deg dense series -> ml.s4_train_risk.forecast_at -> forecast for the 7 days after the last COMPLETE UTC day.
"""
import json
import sys
from datetime import date, datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

from ml import config as C
from ml.firms_api import FORCED_PLATFORM, GROUPS, NRT_SOURCES, FirmsClient, FirmsError
from ml.harmonize_core import harmonize_table, join_platforms
from ml.model_defs import CalibratedLogModel  # noqa: F401  (needed to unpickle)
from ml.s1_aggregate import EPOCH_1970, PART_FIELDS, merge, reduce_chunk
from ml.s4_train_risk import BLOCK, NLAT1, NLON1, dense_series, forecast_at, window_sums

CACHE_FILE = C.LIVE_DIR / "live_platform_cellday.npz"
STATE_FILE = C.LIVE_DIR / "live_state.json"
C_GROUPS = set(GROUPS)
REFETCH_RECENT_DAYS = 3            # these days are re-downloaded on every refresh


def utc_today():
    return datetime.now(timezone.utc).date()


# ----------------------------------------------------------------------------- cache
def load_cache():
    """-> (dict of platform cell-day arrays with ABSOLUTE days, state dict)."""
    if not CACHE_FILE.exists():
        return {k: np.zeros(0) for k in PART_FIELDS}, {"fetched": {}}
    d = np.load(CACHE_FILE, allow_pickle=False)
    st = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"fetched": {}}
    st.setdefault("fetched", {})
    cache = {k: d[k] for k in PART_FIELDS}
    keep = np.isin(cache["plat"], list(C.PLATFORMS))          # drop platforms that are no longer used (NOAA-20 / NOAA-21)
    if not keep.all():
        cache = {k: v[keep] for k, v in cache.items()}
        st["fetched"] = {k: v for k, v in st["fetched"].items() if k.split("|")[0] in C_GROUPS}
    return cache, st


def save_cache(cache, state):
    C.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_FILE.with_name("live_platform_cellday.tmp.npz")
    np.savez_compressed(tmp, **{k: cache[k] for k in PART_FIELDS})
    tmp.replace(CACHE_FILE)
    STATE_FILE.write_text(json.dumps(state))


def _drop_days(cache, plats, days):
    """Remove cached rows of the given platform ids on the given absolute days."""
    if len(cache["day"]) == 0:
        return cache
    kill = np.isin(cache["day"], list(days)) & np.isin(cache["plat"], list(plats))
    return {k: v[~kill] for k, v in cache.items()}


def _append(cache, agg):
    key = agg.index.to_numpy()
    span = C.N_LAT * C.N_LON
    new = {"cell": (key % span).astype(np.int32), "day": ((key // span) % 100000).astype(np.int32),
           "plat": ((key // span) // 100000).astype(np.int8),
           "cnt": agg["cnt"].to_numpy().astype(np.int32), "frp_sum": agg["frp_sum"].to_numpy().astype(np.float32),
           "frp_max": agg["frp_max"].to_numpy().astype(np.float32),
           "night_cnt": agg["night_cnt"].to_numpy().astype(np.int32), "hiconf_cnt": agg["hiconf_cnt"].to_numpy().astype(np.int32)}
    return {k: np.concatenate([cache[k].astype(new[k].dtype), new[k]]) for k in PART_FIELDS}


# ----------------------------------------------------------------------------- download
def plan_requests(today, window, fetched):
    """-> {group: [(start_date, n_days), ...]} covering the days that still have to be (re)downloaded."""
    days = [today - timedelta(days=k) for k in range(window - 1, -1, -1)]
    recent = {today - timedelta(days=k) for k in range(REFETCH_RECENT_DAYS)}
    plan = {}
    for g in NRT_SOURCES:
        need = [d for d in days if d in recent or f"{g}|{d.isoformat()}" not in fetched]
        runs, run = [], []
        for d in need:
            if run and (d - run[-1]).days == 1 and len(run) < C.FIRMS_MAX_DAYS:
                run.append(d)
            else:
                if run:
                    runs.append(run)
                run = [d]
        if run:
            runs.append(run)
        plan[g] = [(r[0], len(r)) for r in runs]
    return plan


def refresh(client=None, today=None, window=None, log=print, progress=None):
    """Download what is missing/stale, update the cache, return (cache, state). Raises FirmsKeyError if the key is bad;
    other per-source failures are recorded in state["errors"] and the previous cache is kept for those days."""
    client = client or FirmsClient()
    today = today or utc_today()
    window = window or C.LIVE_WINDOW_DAYS
    cache, state = load_cache()
    fetched = state["fetched"]
    plan = plan_requests(today, window, fetched)
    errors = {}
    total = sum(len(r) for r in plan.values())
    done = 0
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for g, reqs in plan.items():
        src = NRT_SOURCES[g]
        forced = FORCED_PLATFORM[src]
        plats = [forced] if forced is not None else list(C.MODIS_IDS)
        for start, n in reqs:
            days = [start + timedelta(days=i) for i in range(n)]
            done += 1
            msg = f"FIRMS live download {done}/{total}: {src} {start} (+{n} d)"
            log(msg)
            if progress:
                progress(msg)
            try:
                df = client.area(src, start, n)
            except FirmsError as e:
                if "MAP_KEY" in str(e):
                    raise
                errors[src] = str(e)
                log(f"  ! {src} {start} (+{n} d): {e}")
                continue
            agg = None
            if not df.empty:
                agg, _ = reduce_chunk(df, EPOCH_1970, forced)
            abs_days = {(d - EPOCH_1970).days for d in days}
            cache = _drop_days(cache, plats, abs_days)
            if agg is not None and len(agg):
                cache = _append(cache, agg)
            for d in days:
                fetched[f"{g}|{d.isoformat()}"] = now
    # forget days older than the window
    cut = (today - timedelta(days=window + 5) - EPOCH_1970).days
    if len(cache["day"]):
        keep = cache["day"] >= cut
        cache = {k: v[keep] for k, v in cache.items()}
    lo = (today - timedelta(days=window + 5)).isoformat()
    state["fetched"] = {k: v for k, v in fetched.items() if k.split("|")[1] >= lo}
    state["fetched_at"] = now
    state["errors"] = errors
    state["today"] = today.isoformat()
    save_cache(cache, state)
    return cache, state


# ----------------------------------------------------------------------------- harmonise + forecast
def build_live(cache, today=None, window=None, models=None, risk_model=None, clim=None):
    # clim: optional (180, 360) long-run weekly level per cell. Off by default - see the note on `mean_week` in forecast_at.
    """Harmonise the cached detections and forecast.

    Returns dict:
      days        list[date] (window, oldest first)       as_of  last COMPLETE UTC day (= today - 1)
      rows        dict day(int rel. to days[0]), cell, h_cnt, h_frp, m_cnt, v_cnt   (harmonised cell-days, 0.25 deg)
      n_v_day / n_m_day  satellites that reported per day
      risk        dict of arrays (ilat, ilon, forecast7, last7, prev7, base_week) for as_of
    """
    today = today or utc_today()
    window = window or C.LIVE_WINDOW_DAYS
    start = today - timedelta(days=window - 1)
    off = (start - EPOCH_1970).days
    days = [start + timedelta(days=i) for i in range(window)]
    sel = (cache["day"] >= off) & (cache["day"] <= off + window - 1) if len(cache["day"]) else np.zeros(0, dtype=bool)
    if not sel.any():
        return {"days": days, "as_of": today - timedelta(days=1), "rows": None, "risk": None,
                "n_v_day": np.zeros(window, dtype=np.int8), "n_m_day": np.zeros(window, dtype=np.int8)}
    d = {k: cache[k][sel] for k in PART_FIELDS}
    d["day"] = (d["day"] - off).astype(np.int16)
    t = join_platforms(d, window)
    models = models or (joblib.load(C.HARM_MODEL_COUNT), joblib.load(C.HARM_MODEL_FRP))
    res = harmonize_table(t, models)
    dd = t["day"].to_numpy().astype(np.int64)
    n_v = np.zeros(window, dtype=np.int8)
    n_m = np.zeros(window, dtype=np.int8)
    n_v[dd] = t["n_v"].to_numpy().astype(np.int8)
    n_m[dd] = t["n_m"].to_numpy().astype(np.int8)
    rows = {"day": dd.astype(np.int32), "cell": t["cell"].to_numpy().astype(np.int32), "h_cnt": res["h_cnt"], "h_frp": res["h_frp"],
            "m_cnt": t["m_cnt_raw"].to_numpy().astype(np.float32), "v_cnt": t["v_cnt_raw"].to_numpy().astype(np.float32)}

    risk = None
    as_idx = window - 2                                   # yesterday: the last complete UTC day
    if as_idx >= 28:
        risk_model = risk_model or joblib.load(C.RISK_MODEL)["model"]
        D = dense_series({"cell": rows["cell"], "day": rows["day"], "h_cnt": rows["h_cnt"]}, window)
        D[window - 1] = 0                                 # today is partial: never feed it to the forecast
        cum = window_sums(D)
        risk = forecast_at(risk_model, D, cum, as_idx, mean_week=clim)
    return {"days": days, "as_of": days[as_idx] if as_idx >= 0 else today, "rows": rows, "risk": risk,
            "n_v_day": n_v, "n_m_day": n_m}


def main():
    try:
        client = FirmsClient()
    except FirmsError as e:
        sys.exit(str(e))
    cache, state = refresh(client)
    live = build_live(cache)
    r = live["risk"]
    print("window:", live["days"][0], "->", live["days"][-1], "| as of", live["as_of"], "| errors:", state.get("errors") or "none")
    if r is None:
        print("no forecast (not enough days or no data)")
        return
    f, b = float(r["forecast7"].sum()), float(r["base_week"].sum())
    print(f"global: last 7 d {r['last7'].sum():,.0f} | forecast next 7 d {f:,.0f} | typical week {b:,.0f} | {len(r['ilat'])} active 1 deg cells")
    top = np.argsort(-r["forecast7"])[:10]
    for i in top:
        print(f"  cell {-90 + r['ilat'][i] + .5:7.1f},{-180 + r['ilon'][i] + .5:7.1f}  last7 {r['last7'][i]:9,.0f}  forecast {r['forecast7'][i]:9,.0f}")


if __name__ == "__main__":
    main()
