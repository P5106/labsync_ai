"""STEP 0 - download the whole FIRMS record through the API and store it as compact monthly aggregates.

    python -m ml.s0_fetch_firms                       # everything: MODIS 2000-11 -> yesterday, VIIRS 2012-01 -> yesterday
    python -m ml.s0_fetch_firms --viirs-from 2019-01-01   # shorter run (VIIRS only needed for the overlap / training period)
    python -m ml.s0_fetch_firms --dry-run             # print the request plan and stop
    python -m ml.s0_fetch_firms --groups modis        # one platform group (modis | snpp)
    python -m ml.s0_fetch_firms --refresh-months 2    # force-refetch the last 2 months (e.g. after NRT -> SP reprocessing)

Why monthly aggregates instead of raw CSVs: a global year of VIIRS is >20 M rows. Every API answer is quality-filtered
and reduced on the fly (ml.s1_aggregate.reduce_chunk) to (platform, day, 0.25 deg cell) statistics, so the disk
footprint of the full 2000 -> today record is a few GB instead of tens of GB.

Resumable: a month that is complete is never downloaded again. Months fetched from near-real-time data are upgraded to
standard-processing data automatically once FIRMS has reprocessed them. Parts are written atomically.

Order of use:  s0 (this) -> python -m ml.run_pipeline   (s1 merge, s2 train MODIS->VIIRS, s3 convert the WHOLE record to the
VIIRS scale, s4 early-warning model).  `python -m ml.run_pipeline --fetch` runs this step first.
"""
import argparse
import sys
import time
from datetime import date, datetime, timedelta, timezone

from ml import config as C
from ml.firms_api import GROUPS, FirmsClient, FirmsError, FirmsKeyError, chunk_month, source_for
from ml.s1_aggregate import EPOCH_1970, SCHEMA, add_stats, load_part, merge, new_stats, reduce_chunk, save_part

MODIS_FROM_DEFAULT = C.GROUP_START_FALLBACK["modis"]
VIIRS_FROM_DEFAULT = C.GROUP_START_FALLBACK["snpp"]


def months(start, end):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = y + (m == 12), m % 12 + 1


def month_end(y, m):
    return date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)


def part_path(group, y, m):
    return C.PARTS_DIR / f"{group}_{y:04d}-{m:02d}.npz"


def needs_fetch(group, y, m, avail, last_day, force_from=None, today=None, upgrade_schema=False):
    path = part_path(group, y, m)
    if force_from is not None and date(y, m, 1) >= force_from:
        return True
    if not path.exists():
        return True
    meta = load_part(path)["meta"]
    if not meta.get("complete"):
        return True
    if upgrade_schema and meta.get("schema", 1) < SCHEMA:      # no duplicate stats / time range / low-confidence counts yet
        return True
    # fetched from near-real-time data, but standard processing has since caught up -> replace it
    sp = GROUPS[group][0]
    if "NRT" in meta.get("kinds", []) and source_for(group, month_end(y, m), avail, today) == sp:
        return True
    return False


def fetch_month(client, group, y, m, avail, last_day, today=None, log=print):
    """Download + aggregate one (group, month). Returns (agg DataFrame | None, meta)."""
    forced = GROUPS[group][2]
    chunks = chunk_month(group, y, m, avail, last_day, today)
    parts, kinds, n_rows, failed = [], set(), 0, 0
    tot = new_stats()
    for start, n, src in chunks:
        try:
            df = client.area(src, start, n)
        except FirmsKeyError:
            raise
        except FirmsError as e:
            log(f"    ! {src} {start} (+{n} d): {e}")
            failed += 1
            continue
        kinds.add("SP" if src.endswith("_SP") else "NRT")
        if df.empty:
            continue
        n_rows += len(df)
        agg, st = reduce_chunk(df, EPOCH_1970, forced)
        add_stats(tot, st)
        if agg is not None:
            parts.append(agg)
    agg = merge(parts) if parts else None
    meta = {"group": group, "year": y, "month": m, "kinds": sorted(kinds), "requests": len(chunks), "failed": failed,
            "rows_raw": n_rows, "duplicates_removed": tot["duplicates_removed"], "dedupe_applied_rows": tot["dedupe_applied_rows"],
            "rows_low_confidence": tot["low_confidence"], "rows_type_filtered": tot["type_filtered"], "rows_kept": tot["kept"],
            "by_platform": tot["by_platform"], "complete": bool(failed == 0 and month_end(y, m) <= last_day),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return agg, meta


def build_plan(groups, modis_from, viirs_from, last_day, avail, force_from=None, today=None, upgrade_schema=False):
    plan = []
    for g in groups:
        start = modis_from if g == "modis" else viirs_from
        sp, nrt, _ = GROUPS[g]
        mins = [avail[s]["min"] for s in (sp, nrt) if avail and s in avail]
        if mins:
            start = max(start, min(mins))
        elif g != "modis":
            start = max(start, C.GROUP_START_FALLBACK[g])
        for y, m in months(start, last_day):
            if needs_fetch(g, y, m, avail, last_day, force_from, today, upgrade_schema):
                plan.append((g, y, m))
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--modis-from", type=date.fromisoformat, default=MODIS_FROM_DEFAULT)
    ap.add_argument("--viirs-from", type=date.fromisoformat, default=VIIRS_FROM_DEFAULT)
    ap.add_argument("--to", type=date.fromisoformat, default=None, help="last day (default: yesterday, UTC)")
    ap.add_argument("--refresh-months", type=int, default=0, help="always refetch the most recent N months")
    ap.add_argument("--upgrade-schema", action="store_true",
                    help="re-download months stored before schema 2 (adds duplicate stats, acquisition-time range, low-confidence counts)")
    ap.add_argument("--max-months", type=int, default=0, help="stop after N (group, month) downloads - for staged runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    try:
        client = FirmsClient()
    except FirmsKeyError as e:
        sys.exit(str(e))
    today = datetime.now(timezone.utc).date()
    last_day = a.to or (today - timedelta(days=1))
    avail = client.availability()
    if avail:
        print("FIRMS availability:", {k: f"{v['min']}..{v['max']}" for k, v in sorted(avail.items())})
    else:
        print("! could not read /data_availability - falling back to built-in start dates and an SP lag of 120 days")
    st = client.key_status()
    if st:
        print("MAP_KEY status:", st)

    force_from = None
    if a.refresh_months > 0:
        y, m = last_day.year, last_day.month
        for _ in range(a.refresh_months - 1):
            y, m = y - (m == 1), (m - 2) % 12 + 1
        force_from = date(y, m, 1)
    plan = build_plan(a.groups, a.modis_from, a.viirs_from, last_day, avail, force_from, today, a.upgrade_schema)
    n_req = sum(len(chunk_month(g, y, m, avail, last_day, today)) for g, y, m in plan)
    print(f"Plan: {len(plan)} (platform group, month) parts to download, ~{n_req} API requests "
          f"(5 days each; the key allows 5000 transactions / 10 min).")
    if a.dry_run or not plan:
        return 0
    if a.max_months:
        plan = plan[:a.max_months]

    C.PARTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, (g, y, m) in enumerate(plan, 1):
        try:
            agg, meta = fetch_month(client, g, y, m, avail, last_day, today)
        except FirmsKeyError as e:
            sys.exit(str(e))
        if agg is None:
            import pandas as pd
            agg = pd.DataFrame({k: [] for k in ("cnt", "frp_sum", "frp_max", "night_cnt", "hiconf_cnt", "low_cnt", "tmin", "tmax")})
        save_part(part_path(g, y, m), agg, meta)
        print(f"[{i}/{len(plan)}] {g} {y}-{m:02d}: {meta['rows_raw']:,} detections ({meta['duplicates_removed']:,} exact duplicates removed), {len(agg):,} cell-days, "
              f"{'/'.join(meta['kinds']) or 'no data'}{'' if meta['complete'] else '  (incomplete - will be retried)'}"
              f"  [{time.time() - t0:.0f}s]", flush=True)
    print("Done. Next:  python -m ml.run_pipeline --force")
    return 0


if __name__ == "__main__":
    sys.exit(main())
