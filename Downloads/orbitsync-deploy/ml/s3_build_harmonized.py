"""STEP 3 - apply the trained harmonizer and write the table served by the API (VIIRS scale).

For every (day, 0.25deg cell) that either family detected:
    v_obs  = what VIIRS actually reported                                            (per VIIRS platform)
    conv   = ML estimate of what VIIRS would report, from the MODIS statistics       (per VIIRS platform)
             x coverage-gap factor (VIIRS also sees small fires in cells where MODIS saw nothing)
    harmonised = v_obs      when SNPP was observing that day    (reference sensor: used as is, nominal = 1)
               = conv       when only MODIS was observing       (MODIS converted to the SNPP scale)
    "SNPP-equivalent detections" (1 unit = one Suomi-NPP detection).

`conv` is also stored for every MODIS-detected row (columns c_cnt / c_frp) so the app can show how well MODIS-converted
totals match real VIIRS totals in the overlap period (Cross-Sensor Analytics).

Because everything is normalised per active platform, the harmonised series stays comparable when the
constellation changes (MODIS: Terra only after Aqua retires).

Run:  python -m ml.s3_build_harmonized
"""
import json
from datetime import timedelta

import joblib
import numpy as np

from ml import config as C
from ml.harmonize_core import harmonize_table, join_platforms
from ml.model_defs import CalibratedLogModel  # noqa: F401  (needed to unpickle)


BLOCK_DAYS = 366      # the whole record is converted one year at a time (bounded memory for 2000 -> today)


def main():
    from datetime import date
    import pandas as pd
    d_all = dict(np.load(C.AGG_FILE, allow_pickle=False))
    epoch = date.fromisoformat(str(d_all["epoch"]))
    n_days = int(d_all["day"].max()) + 1
    models = (joblib.load(C.HARM_MODEL_COUNT), joblib.load(C.HARM_MODEL_FRP))
    day_all = d_all["day"]
    out = {k: [] for k in ("day", "cell", "m_cnt", "m_frp", "v_cnt", "v_frp", "h_cnt", "h_frp", "c_cnt", "c_frp")}
    n_m_day = np.zeros(n_days, dtype=np.int8)
    n_v_day = np.zeros(n_days, dtype=np.int8)
    for lo in range(0, n_days, BLOCK_DAYS):
        hi = min(lo + BLOCK_DAYS, n_days)
        sel = (day_all >= lo) & (day_all < hi)
        if not sel.any():
            continue
        blk = {k: (v[sel] if getattr(v, "ndim", 0) == 1 else v) for k, v in d_all.items()}
        t = join_platforms(blk, n_days)
        res = harmonize_table(t, models)
        dd = t["day"].to_numpy()
        n_m_day[dd] = t["n_m"].to_numpy().astype(np.int8)
        n_v_day[dd] = t["n_v"].to_numpy().astype(np.int8)
        out["day"].append(dd.astype(np.int16))
        out["cell"].append(t["cell"].to_numpy().astype(np.int32))
        out["m_cnt"].append(t["m_cnt_raw"].to_numpy().astype(np.int32))
        out["m_frp"].append(t["m_frp_raw"].to_numpy().astype(np.float32))
        out["v_cnt"].append(t["v_cnt_raw"].to_numpy().astype(np.int32))
        out["v_frp"].append(t["v_frp_raw"].to_numpy().astype(np.float32))
        out["h_cnt"].append(np.round(res["h_cnt"], 3))
        out["h_frp"].append(np.round(res["h_frp"], 2))
        out["c_cnt"].append(np.round(res["c_cnt"], 3).astype(np.float32))
        out["c_frp"].append(np.round(res["c_frp"], 2).astype(np.float32))
        print(f"  days {lo}-{hi - 1} (from {epoch + timedelta(days=lo)}): {len(t):,} cell-days harmonised", flush=True)
        del t, res, blk
    del d_all
    cat = {k: np.concatenate(v) for k, v in out.items()}
    del out
    order = np.lexsort((cat["cell"], cat["day"]))          # rows must be sorted by (day, cell)
    cat = {k: v[order] for k, v in cat.items()}
    n = len(cat["day"])
    np.savez_compressed(C.HARM_FILE, **cat, n_m_day=n_m_day, n_v_day=n_v_day, epoch=np.array(str(epoch)))

    # sanity summary by month (+ how much of the record is MODIS-only, i.e. converted to the VIIRS scale)
    dates = pd.to_datetime([str(epoch + timedelta(days=int(x))) for x in cat["day"]])
    df = pd.DataFrame({"mon": dates.strftime("%Y-%m"), "m": cat["m_cnt"], "v": cat["v_cnt"], "h": cat["h_cnt"], "c": cat["c_cnt"]})
    print(df.groupby("mon").sum().round(0).tail(24))
    summary = {"rows": int(n), "totals": {"modis_raw": float(df["m"].sum()), "viirs_raw": float(df["v"].sum()),
                                           "harmonized": float(df["h"].sum()), "modis_converted": float(df["c"].sum())},
               "days": int(n_days), "modis_only_days_converted": int(((n_v_day == 0) & (n_m_day > 0)).sum()),
               "viirs_observed_days": int((n_v_day > 0).sum()),
               "first_day": str(epoch), "last_day": str(epoch + timedelta(days=n_days - 1)),
               "unit": "SNPP-equivalent detections (1 unit = one Suomi-NPP VIIRS detection)"}
    prev = json.loads(C.METRICS_FILE.read_text()) if C.METRICS_FILE.exists() else {}
    prev["harmonized_table"] = summary
    C.METRICS_FILE.write_text(json.dumps(prev, indent=2))
    print("saved", C.HARM_FILE, summary)


if __name__ == "__main__":
    main()
