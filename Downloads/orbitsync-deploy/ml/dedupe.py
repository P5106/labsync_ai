"""Exact-duplicate detection for raw FIRMS detections (applied BEFORE aggregation).

WHY
  Overlapping downloads, re-exported CSV chunks or merged API windows can contain the very same detection twice.
  Counting it twice would inflate hotspot counts and FRP in the calendar.

THE RULE (documented, deterministic)
  Two rows are the SAME OBSERVATION - and the second is removed - only if ALL of these are identical:
      1. satellite            (Terra, Aqua, SNPP)
      2. acquisition date     (acq_date, UTC)
      3. acquisition time     (acq_time, HHMM UTC)
      4. location             (latitude and longitude rounded to 5 decimals ~ 1 m; FIRMS itself reports 5 decimals)
  Of a duplicate group the row with the highest confidence is kept (ties: the first one).

WHAT IS *NOT* A DUPLICATE (and is therefore always kept)
  * Two detections a few hundred metres apart, even in the same overpass: these can be two genuine fires
    (or two neighbouring pixels of one fire front). Nearby hotspots are NEVER merged or thinned.
  * The same place seen by different satellites (e.g. Terra and Aqua):
    these are independent observations; the harmonizer normalises counts per observing satellite.
  * The same place on a later overpass of the same satellite (different acq_time).

SAFETY
  If the input has no `acq_time` column the rule cannot be applied safely (a satellite can legitimately revisit a
  pixel on the day and night pass), so nothing is removed and the result says so (`applied = False`).
"""
import numpy as np
import pandas as pd

COORD_DECIMALS = 5
RULE_TEXT = ("Same satellite + same acquisition date + same acquisition time (UTC) + identical latitude/longitude "
             "(5 decimals, ~1 m). Highest-confidence row kept. Nearby but different pixels, other satellites and "
             "later overpasses are never removed.")


def _conf_rank(conf):
    """Numeric rank for a FIRMS confidence value (MODIS 0-100, VIIRS l/n/h) - used only to choose which duplicate to keep."""
    s = conf.astype(str).str.strip().str.lower()
    num = pd.to_numeric(s, errors="coerce")
    cls = s.map({"l": 10.0, "low": 10.0, "n": 50.0, "nominal": 50.0, "h": 90.0, "high": 90.0})
    return num.fillna(cls).fillna(0).to_numpy(dtype=np.float64)


def drop_exact_duplicates(df, plat):
    """Remove exact duplicate observations.

    df    : raw detections (needs latitude, longitude, acq_date, acq_time, confidence)
    plat  : array-like of platform ids aligned with df (None / NaN rows are ignored by the caller)
    Returns (clean_df, plat_clean, stats) where stats = {"applied", "checked", "removed", "by_platform": {plat: removed}}.
    """
    plat = np.asarray(plat)
    n = len(df)
    stats = {"applied": False, "checked": int(n), "removed": 0, "by_platform": {}}
    need = {"latitude", "longitude", "acq_date", "acq_time"}
    if n == 0 or not need.issubset(df.columns):
        return df, plat, stats
    stats["applied"] = True
    key = pd.DataFrame({
        "p": plat,
        "d": df["acq_date"].astype(str).to_numpy(),
        "t": df["acq_time"].astype(str).str.strip().str.zfill(4).to_numpy(),
        "la": np.round(df["latitude"].to_numpy(dtype=np.float64), COORD_DECIMALS),
        "lo": np.round(df["longitude"].to_numpy(dtype=np.float64), COORD_DECIMALS),
    })
    dup = key.duplicated(keep=False).to_numpy()
    if not dup.any():
        return df, plat, stats
    # among duplicate groups keep the row with the highest confidence (stable: ties -> first occurrence)
    rank = _conf_rank(df["confidence"]) if "confidence" in df.columns else np.zeros(n)
    key["rank"] = rank
    key["pos"] = np.arange(n)
    order = key[dup].sort_values(["rank", "pos"], ascending=[False, True], kind="mergesort")
    losers = order[order.duplicated(subset=["p", "d", "t", "la", "lo"], keep="first")]["pos"].to_numpy()
    keep = np.ones(n, dtype=bool)
    keep[losers] = False
    stats["removed"] = int(len(losers))
    if len(losers):
        vals, cnt = np.unique(plat[losers], return_counts=True)
        stats["by_platform"] = {int(v): int(c) for v, c in zip(vals, cnt)}
    return df[keep], plat[keep], stats
