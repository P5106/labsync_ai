"""STEP 1 - aggregate FIRMS detections to (platform, day, 0.25deg cell).

Two inputs are merged (either or both):
  * raw FIRMS CSV downloads in data/raw/        (fire_archive*.csv / fire_nrt*.csv, streamed in chunks)
  * monthly parts written by ml/s0_fetch_firms.py in data/processed/firms_parts/   (FIRMS API, 2000 -> today)
If a (platform, day) exists in both, the API parts win so nothing is counted twice.

Output: data/processed/platform_cellday.npz with parallel arrays
    plat, day, cell, cnt, frp_sum, frp_max, night_cnt, hiconf_cnt           (always)
    low_cnt, tmin, tmax                                                     (schema 2; zeros / -1 = "not recorded")
      low_cnt : detections of that cell-day that the quality filter removed (MODIS conf < 30, VIIRS "low"); they are NOT in cnt
      tmin/tmax: earliest / latest acquisition time of the kept detections, minutes after 00:00 UTC (-1 = unknown)
Exact duplicate observations are removed first (ml/dedupe.py) and everything is counted in data/processed/processing_report.json.
Run:  python -m ml.s1_aggregate      (from the project root)
"""
import json
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ml import config as C
from ml.dedupe import drop_exact_duplicates

USECOLS = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight", "type"]
CHUNK = 1_500_000
CELL_SPAN = C.N_LAT * C.N_LON  # 1,036,800 cells


EPOCH_1970 = date(1970, 1, 1)   # parts store ABSOLUTE days (since 1970) so they do not depend on the record's epoch
PART_FIELDS = ("plat", "day", "cell", "cnt", "frp_sum", "frp_max", "night_cnt", "hiconf_cnt")
OPTIONAL_FIELDS = ("low_cnt", "tmin", "tmax")          # schema 2 (absent in parts written before duplicate handling existed)
OPTIONAL_DEFAULT = {"low_cnt": 0, "tmin": -1, "tmax": -1}
OPTIONAL_DTYPE = {"low_cnt": np.int32, "tmin": np.int16, "tmax": np.int16}
ALL_FIELDS = PART_FIELDS + OPTIONAL_FIELDS
SCHEMA = 2


def find_csvs():
    return sorted(C.RAW_DIR.rglob("fire_archive*.csv")) + sorted(C.RAW_DIR.rglob("fire_nrt*.csv"))


def find_parts():
    return sorted(C.PARTS_DIR.glob("*.npz")) if C.PARTS_DIR.exists() else []


def assign_platform(df, forced_plat=None):
    """Platform id per row: forced (API source already tells the satellite) or mapped from the `satellite` column."""
    if forced_plat is not None:
        return pd.Series(np.full(len(df), forced_plat, dtype=np.int8), index=df.index)
    return df["satellite"].astype(str).str.strip().map(C.PLATFORM_ALIASES)


def _minute_of_day(acq_time):
    """FIRMS acq_time ('0215', 215, '1349') -> minutes after 00:00 UTC; NaN when missing / invalid."""
    t = pd.to_numeric(pd.Series(acq_time).astype(str).str.strip(), errors="coerce").to_numpy(dtype=np.float64)
    hh, mm = np.floor(t / 100.0), t % 100.0
    m = hh * 60.0 + mm
    m[(hh > 23) | (mm > 59) | (t < 0)] = np.nan
    return m


def new_stats():
    return {"rows": 0, "unknown_platform": 0, "duplicates_removed": 0, "dedupe_applied_rows": 0, "type_filtered": 0,
            "low_confidence": 0, "kept": 0, "by_platform": {}}


def add_stats(total, st):
    """Accumulate the per-chunk stats dict returned by reduce_chunk into `total` (in place)."""
    for k in ("rows", "unknown_platform", "duplicates_removed", "dedupe_applied_rows", "type_filtered", "low_confidence", "kept"):
        total[k] += int(st.get(k, 0))
    for p, d in st.get("by_platform", {}).items():
        cur = total["by_platform"].setdefault(str(p), {"rows": 0, "duplicates_removed": 0, "low_confidence": 0, "kept": 0})
        for k in cur:
            cur[k] += int(d.get(k, 0))
    return total


def reduce_chunk(df, epoch, forced_plat=None):
    """Filter one chunk and return an aggregated DataFrame indexed by a combined int64 key, plus a stats dict.

    Order: map satellite -> platform, REMOVE EXACT DUPLICATES (ml/dedupe.py), drop non-vegetation types, split by quality
    (kept vs low-confidence), aggregate. Low-confidence detections are counted in `low_cnt` but never enter `cnt` / FRP,
    so the harmonised record is unchanged.
    API responses have no `type` column (static sources cannot be dropped there) - the type filter only runs when it exists.
    """
    stats = new_stats()
    stats["rows"] = len(df)
    plat = assign_platform(df, forced_plat)
    ok = plat.notna().to_numpy()
    stats["unknown_platform"] = int((~ok).sum())
    df = df[ok].copy()
    plat_arr = plat[ok].to_numpy().astype(np.int8)
    raw_by = np.bincount(plat_arr.astype(np.int64), minlength=len(C.PLATFORMS)) if len(plat_arr) else np.zeros(len(C.PLATFORMS), int)

    # --- exact duplicates --------------------------------------------------
    df, plat_arr, dd = drop_exact_duplicates(df, plat_arr)
    stats["duplicates_removed"] = dd["removed"]
    stats["dedupe_applied_rows"] = dd["checked"] if dd["applied"] else 0
    df["plat"] = plat_arr

    # --- vegetation-fire type ----------------------------------------------
    if "type" in df.columns:
        before = len(df)
        df = df[df["type"].isin(C.KEEP_TYPES)]
        stats["type_filtered"] = before - len(df)

    # --- quality classes ----------------------------------------------------
    conf = df["confidence"].astype(str)
    is_modis = df["plat"].isin(C.MODIS_IDS).to_numpy()
    conf_num = pd.to_numeric(conf, errors="coerce").fillna(0).to_numpy()
    keep = np.where(is_modis, conf_num >= C.MODIS_MIN_CONFIDENCE, ~conf.isin(C.VIIRS_DROP_CONFIDENCE).to_numpy())
    hi = np.where(is_modis, conf_num >= 80, conf.isin(["h", "H"]).to_numpy()) & keep
    stats["low_confidence"] = int((~keep).sum())
    stats["kept"] = int(keep.sum())
    pl = df["plat"].to_numpy().astype(np.int64)
    low_by = np.bincount(pl[~keep], minlength=len(C.PLATFORMS)) if len(pl) else np.zeros(len(C.PLATFORMS), int)
    kept_by = np.bincount(pl[keep], minlength=len(C.PLATFORMS)) if len(pl) else np.zeros(len(C.PLATFORMS), int)
    for p in range(len(C.PLATFORMS)):
        if raw_by[p] or low_by[p] or kept_by[p]:
            stats["by_platform"][str(p)] = {"rows": int(raw_by[p]), "duplicates_removed": int(dd["by_platform"].get(p, 0)),
                                            "low_confidence": int(low_by[p]), "kept": int(kept_by[p])}
    if not keep.any():
        return None, stats

    # --- grid + day index --------------------------------------------------
    ilat = np.clip(np.floor((df["latitude"].to_numpy() + 90.0) / C.CELL_DEG).astype(np.int64), 0, C.N_LAT - 1)
    ilon = np.clip(np.floor((df["longitude"].to_numpy() + 180.0) / C.CELL_DEG).astype(np.int64), 0, C.N_LON - 1)
    cell = ilat * C.N_LON + ilon
    lut = {d: (pd.Timestamp(d).date() - epoch).days for d in df["acq_date"].unique()}
    day = df["acq_date"].map(lut).to_numpy().astype(np.int64)
    key = (pl * 100000 + day) * CELL_SPAN + cell
    frp = df["frp"].to_numpy(dtype=np.float64)
    minute = _minute_of_day(df["acq_time"]) if "acq_time" in df.columns else np.full(len(df), np.nan)

    out = pd.DataFrame({
        "key": key,
        "keep": keep.astype(np.int32),
        "frp": np.where(keep, frp, 0.0),
        "frp_k": np.where(keep, frp, np.nan),
        "night": ((df["daynight"].to_numpy() == "N") & keep).astype(np.int32),
        "hi": hi.astype(np.int32),
        "low": (~keep).astype(np.int32),
        "t_k": np.where(keep, minute, np.nan),
    })
    g = out.groupby("key", sort=False)
    agg = pd.DataFrame({
        "cnt": g["keep"].sum(),
        "frp_sum": g["frp"].sum(),
        "frp_max": g["frp_k"].max(),
        "night_cnt": g["night"].sum(),
        "hiconf_cnt": g["hi"].sum(),
        "low_cnt": g["low"].sum(),
        "tmin": g["t_k"].min(),
        "tmax": g["t_k"].max(),
    })
    agg = agg[agg["cnt"] > 0]                 # cell-days that only had low-confidence rows are not part of the record
    agg["frp_max"] = agg["frp_max"].fillna(0.0)
    return agg, stats


def merge(parts):
    allp = pd.concat(parts)
    g = allp.groupby(level=0, sort=False)
    out = pd.DataFrame({
        "cnt": g["cnt"].sum(),
        "frp_sum": g["frp_sum"].sum(),
        "frp_max": g["frp_max"].max(),
        "night_cnt": g["night_cnt"].sum(),
        "hiconf_cnt": g["hiconf_cnt"].sum(),
    })
    out["low_cnt"] = g["low_cnt"].sum() if "low_cnt" in allp.columns else 0
    out["tmin"] = g["tmin"].min() if "tmin" in allp.columns else np.nan       # NaN = unknown (groupby min/max skip NaN)
    out["tmax"] = g["tmax"].max() if "tmax" in allp.columns else np.nan
    return out


def _opt(agg, name, order):
    """Optional column of an aggregate as a typed numpy array (defaults when absent); NaN times -> -1."""
    if name in agg.columns:
        a = agg[name].to_numpy()[order]
        if name in ("tmin", "tmax"):
            a = np.nan_to_num(a.astype(np.float64), nan=-1.0)
        return a.astype(OPTIONAL_DTYPE[name])
    return np.full(len(order), OPTIONAL_DEFAULT[name], dtype=OPTIONAL_DTYPE[name])


def save_part(path, agg, meta):
    """agg: DataFrame from reduce_chunk/merge built with epoch=EPOCH_1970 -> compact monthly part file."""
    import json
    key = agg.index.to_numpy() if len(agg) else np.zeros(0, dtype=np.int64)
    cell = (key % CELL_SPAN).astype(np.int32)
    rest = key // CELL_SPAN
    day = (rest % 100000).astype(np.int32)
    plat = (rest // 100000).astype(np.int8)
    order = np.lexsort((cell, day, plat))
    C.PARTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, plat=plat[order], day=day[order], cell=cell[order],
        cnt=agg["cnt"].to_numpy()[order].astype(np.int32), frp_sum=agg["frp_sum"].to_numpy()[order].astype(np.float32),
        frp_max=agg["frp_max"].to_numpy()[order].astype(np.float32),
        night_cnt=agg["night_cnt"].to_numpy()[order].astype(np.int32),
        hiconf_cnt=agg["hiconf_cnt"].to_numpy()[order].astype(np.int32),
        low_cnt=_opt(agg, "low_cnt", order), tmin=_opt(agg, "tmin", order), tmax=_opt(agg, "tmax", order),
        meta=np.array(json.dumps({**meta, "schema": SCHEMA})))
    tmp.replace(path)          # atomic: a crashed download never leaves a half-written part


def load_part(path):
    import json
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in PART_FIELDS}
    for k in OPTIONAL_FIELDS:                       # older parts have no such arrays -> "not recorded" defaults
        out[k] = d[k] if k in d.files else np.full(len(out["day"]), OPTIONAL_DEFAULT[k], dtype=OPTIONAL_DTYPE[k])
    out["meta"] = json.loads(str(d["meta"])) if "meta" in d.files else {}
    return out


def main():
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    files, parts = find_csvs(), find_parts()
    if not files and not parts:
        sys.exit(f"No FIRMS data found. Either copy the DL_FIRE_* CSVs to {C.RAW_DIR} or download through the API:\n"
                 f"    python -m ml.s0_fetch_firms        (needs FIRMS_MAP_KEY in .env)")
    print("Found", len(files), "CSV files and", len(parts), "API parts")
    epoch = C.EPOCH
    for f in files:  # FIRMS archives are date-sorted, so the first row is the earliest date
        first = pd.read_csv(f, usecols=["acq_date"], nrows=1)["acq_date"].iloc[0]
        d = pd.Timestamp(first).date()
        if d < epoch:
            epoch = d
    loaded = [load_part(p) for p in parts]
    for pt in loaded:
        if len(pt["day"]):
            d = EPOCH_1970 + timedelta(days=int(pt["day"].min()))
            if d < epoch:
                epoch = d
    print("Epoch (day 0):", epoch)
    off = (epoch - EPOCH_1970).days                # absolute day -> record day:  day - off

    # ---- API parts: already unique per (platform, day, cell) - just concatenate
    cols = {k: [] for k in ALL_FIELDS}
    for pt in loaded:
        for k in ALL_FIELDS:
            cols[k].append(pt[k])
    cols = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    part_day = cols["day"].astype(np.int64) - off
    part_pd_keys = np.unique(cols["plat"].astype(np.int64) * 100000 + part_day) if len(part_day) else np.zeros(0, dtype=np.int64)

    # ---- CSV downloads (streamed)
    parts_acc, totals, per_file = [], new_stats(), {}
    t0 = time.time()
    for f in files:
        file_tot = new_stats()
        reader = pd.read_csv(
            f, chunksize=CHUNK, usecols=lambda c: c in USECOLS,
            dtype={"confidence": str, "acq_date": str, "acq_time": str, "satellite": str, "daynight": str},
        )
        for i, chunk in enumerate(reader):
            agg, st = reduce_chunk(chunk, epoch)
            add_stats(file_tot, st)
            if agg is not None:
                parts_acc.append(agg)
            if len(parts_acc) >= 6:
                parts_acc = [merge(parts_acc)]
            print(f"  {f.name} chunk {i}: rows={file_tot['rows']:,} kept={file_tot['kept']:,} "
                  f"duplicates removed={file_tot['duplicates_removed']:,}  [{time.time() - t0:.0f}s]", flush=True)
        per_file[f.name] = {k: file_tot[k] for k in ("rows", "kept", "duplicates_removed", "low_confidence", "type_filtered")}
        add_stats(totals, file_tot)

    overlap_dropped = 0
    csv_plat = csv_day = csv_cell = None
    if parts_acc:
        final = merge(parts_acc)
        key = final.index.to_numpy()
        csv_cell = (key % CELL_SPAN).astype(np.int32)
        rest = key // CELL_SPAN
        csv_day = (rest % 100000).astype(np.int64)
        csv_plat = (rest // 100000).astype(np.int8)
        if len(part_pd_keys):      # API parts win over CSV rows for the same (platform, day)
            dup = np.isin(csv_plat.astype(np.int64) * 100000 + csv_day, part_pd_keys)
            overlap_dropped = int(dup.sum())
            if dup.any():
                print(f"  dropping {overlap_dropped:,} CSV cell-days also present in the API parts")
            keep = ~dup
        else:
            keep = np.ones(len(csv_day), dtype=bool)
        csv = {"plat": csv_plat[keep], "day": csv_day[keep], "cell": csv_cell[keep],
               "cnt": final["cnt"].to_numpy()[keep], "frp_sum": final["frp_sum"].to_numpy()[keep],
               "frp_max": final["frp_max"].to_numpy()[keep], "night_cnt": final["night_cnt"].to_numpy()[keep],
               "hiconf_cnt": final["hiconf_cnt"].to_numpy()[keep]}
        order_all = np.arange(len(final))
        for k in OPTIONAL_FIELDS:
            csv[k] = _opt(final, k, order_all)[keep]
    else:
        csv = {k: np.zeros(0) for k in ALL_FIELDS}

    def cat(name, dtype):
        a = np.concatenate([csv[name].astype(dtype), (part_day if name == "day" else cols[name]).astype(dtype)])
        return a

    plat = cat("plat", np.int8)
    day = cat("day", np.int64)
    cell = cat("cell", np.int32)
    order = np.lexsort((cell, day, plat))
    np.savez_compressed(
        C.AGG_FILE,
        plat=plat[order], day=day[order].astype(np.int16), cell=cell[order],
        cnt=cat("cnt", np.int32)[order], frp_sum=cat("frp_sum", np.float32)[order],
        frp_max=cat("frp_max", np.float32)[order], night_cnt=cat("night_cnt", np.int32)[order],
        hiconf_cnt=cat("hiconf_cnt", np.int32)[order],
        low_cnt=cat("low_cnt", np.int32)[order], tmin=cat("tmin", np.int16)[order], tmax=cat("tmax", np.int16)[order],
        epoch=np.array(str(epoch)),
    )
    meta = {"epoch": str(epoch), "files": per_file, "api_parts": len(parts), "total_rows": totals["rows"],
            "kept_rows": totals["kept"], "platform_cellday_rows": int(len(plat)),
            "csv_stats": {k: totals[k] for k in ("rows", "kept", "duplicates_removed", "low_confidence", "type_filtered",
                                                 "unknown_platform", "dedupe_applied_rows")},
            "csv_api_overlap_cellday_dropped": overlap_dropped,
            "first_day": str(epoch + timedelta(days=int(day.min()))) if len(day) else None,
            "last_day": str(epoch + timedelta(days=int(day.max()))) if len(day) else None}
    (C.PROC_DIR / "aggregate_meta.json").write_text(json.dumps(meta, indent=2))
    try:                                                   # data-processing summary shown in the app
        from ml import processing_report
        processing_report.write()
    except Exception as e:                                 # never let the report break the pipeline
        print("  (processing report not written:", e, ")")
    print("DONE", meta, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
