"""Data-processing summary shown in the app ("How Harmonization Works" -> Data processing).

Builds data/processed/processing_report.json from files that already exist - nothing is re-downloaded:
  * the metadata stored with every monthly API part (rows downloaded, and - for parts written with schema 2 - exact
    duplicates removed, low-confidence rows, vegetation-type rows)
  * data/processed/aggregate_meta.json (the same numbers for raw CSV inputs, plus the API-vs-CSV overlap rule)
  * data/processed/platform_cellday.npz (what finally entered the record, per satellite)

HONESTY RULE: a number that was not recorded is reported as null, never as 0. Parts written before duplicate handling
existed (schema 1) only know "rows downloaded" and "rows kept"; the difference is reported as "removed in total
(duplicates + quality filter, not separable)".

Run:  python -m ml.processing_report
"""
import json
from datetime import date, datetime, timedelta, timezone

import numpy as np

from ml import config as C
from ml.dedupe import COORD_DECIMALS, RULE_TEXT

REPORT_FILE = C.PROC_DIR / "processing_report.json"
GROUP_PLATS = {"modis": C.MODIS_IDS, "snpp": [2]}
GROUP_NAME = {"modis": "MODIS (Terra + Aqua)", "snpp": "Suomi NPP (VIIRS)"}


def _full_name(pid):
    return {0: "Terra", 1: "Aqua", 2: "Suomi NPP"}[pid]


def build():
    parts = sorted(C.PARTS_DIR.glob("*.npz")) if C.PARTS_DIR.exists() else []
    groups = {}
    for p in parts:
        d = np.load(p, allow_pickle=False)
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        g = meta.get("group") or p.stem.split("_")[0]
        e = groups.setdefault(g, {"parts": 0, "parts_with_dup_stats": 0, "rows_downloaded": 0, "rows_kept": 0,
                                  "duplicates_removed": 0, "low_confidence_removed": 0, "type_removed": 0})
        e["parts"] += 1
        e["rows_downloaded"] += int(meta.get("rows_raw", 0))
        e["rows_kept"] += int(d["cnt"].sum())
        if meta.get("schema", 1) >= 2 and meta.get("dedupe_applied_rows", 0) > 0:
            e["parts_with_dup_stats"] += 1
            e["duplicates_removed"] += int(meta.get("duplicates_removed", 0))
            e["low_confidence_removed"] += int(meta.get("rows_low_confidence", 0))
            e["type_removed"] += int(meta.get("rows_type_filtered", 0))

    agg_meta = json.loads((C.PROC_DIR / "aggregate_meta.json").read_text()) if (C.PROC_DIR / "aggregate_meta.json").exists() else {}
    csv = agg_meta.get("csv_stats")
    if csv and csv.get("rows"):
        groups["csv"] = {"parts": len(agg_meta.get("files", {})), "parts_with_dup_stats": len(agg_meta.get("files", {})),
                         "rows_downloaded": csv["rows"], "rows_kept": csv["kept"], "duplicates_removed": csv["duplicates_removed"],
                         "low_confidence_removed": csv["low_confidence"], "type_removed": csv["type_filtered"]}

    # ---- what entered the record, per satellite
    per_sat = []
    has_low = has_time = False
    if C.AGG_FILE.exists():
        a = np.load(C.AGG_FILE, allow_pickle=False)
        has_low = "low_cnt" in a.files and bool(a["low_cnt"].sum() > 0)
        has_time = "tmin" in a.files and bool((a["tmin"] >= 0).any())
        for pid in sorted(C.PLATFORMS):
            m = a["plat"] == pid
            n = int(a["cnt"][m].sum())
            hi = int(a["hiconf_cnt"][m].sum())
            per_sat.append({
                "id": pid, "name": _full_name(pid), "family": C.PLATFORMS[pid]["family"], "res_m": C.PLATFORMS[pid]["res_m"],
                "cell_days": int(m.sum()), "detections": n, "high_confidence": hi, "nominal_confidence": n - hi,
                "low_confidence_dropped": int(a["low_cnt"][m].sum()) if has_low and "low_cnt" in a.files else None,
                "frp_total_mw": round(float(a["frp_sum"][m].sum()), 0),
                "first_day": str(date.fromisoformat(str(a["epoch"])) + timedelta(days=int(a["day"][m].min()))) if m.any() else None,
                "last_day": str(date.fromisoformat(str(a["epoch"])) + timedelta(days=int(a["day"][m].max()))) if m.any() else None,
            })

    tot_dl = sum(g["rows_downloaded"] for g in groups.values())
    tot_kept = sum(g["rows_kept"] for g in groups.values())
    known = [g for g in groups.values() if g["parts_with_dup_stats"] > 0]
    n_parts = sum(g["parts"] for g in groups.values())
    n_known = sum(g["parts_with_dup_stats"] for g in groups.values())
    dup_total = sum(g["duplicates_removed"] for g in groups.values()) if n_known else None

    report = {
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duplicate_rule": {
            "text": RULE_TEXT,
            "key": ["satellite", "acq_date (UTC)", "acq_time (UTC, HHMM)", f"latitude ({COORD_DECIMALS} dp)", f"longitude ({COORD_DECIMALS} dp)"],
            "keep": "the row with the highest confidence (ties: first occurrence)",
            "never_removed": ["nearby but different pixels (possibly two real fires)", "the same place seen by a different satellite",
                              "the same place on a later overpass"],
            "skipped_without_acq_time": True,
        },
        "totals": {
            "rows_downloaded": tot_dl, "rows_kept": tot_kept, "removed_in_total": tot_dl - tot_kept,
            "duplicates_removed": dup_total,                 # None = not recorded for any part
            "parts": n_parts, "parts_with_duplicate_stats": n_known,
            "cell_day_rows": int(sum(s["cell_days"] for s in per_sat)),
        },
        "by_source": [{"group": g, "name": GROUP_NAME.get(g, "Raw CSV files"), **v,
                       "removed_in_total": v["rows_downloaded"] - v["rows_kept"],
                       "duplicates_removed": v["duplicates_removed"] if v["parts_with_dup_stats"] else None,
                       "low_confidence_removed": v["low_confidence_removed"] if v["parts_with_dup_stats"] else None}
                      for g, v in sorted(groups.items())],
        "by_satellite": per_sat,
        "api_csv_overlap": {
            "rule": "If a (satellite, day) exists both in an API part and in a raw CSV, the API part wins and the CSV cell-days of "
                    "that satellite-day are dropped, so nothing is counted twice.",
            "csv_cell_days_dropped": agg_meta.get("csv_api_overlap_cellday_dropped"),
        },
        "fields_recorded": {"low_confidence_counts": has_low, "acquisition_time_range": has_time},
        "legacy_note": (None if n_known == n_parts and n_parts else
                        f"{n_parts - n_known} of {n_parts} monthly parts were written before duplicate handling existed, so their "
                        "duplicate counts were not recorded. Re-download them with `python -m ml.s0_fetch_firms --upgrade-schema` "
                        "(then `python -m ml.run_pipeline --force`) to record exact duplicate counts, low-confidence counts and "
                        "acquisition-time ranges."),
    }
    return report


def write():
    rep = build()
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    r = write()
    print(json.dumps(r["totals"], indent=2))
    print(r["legacy_note"])
