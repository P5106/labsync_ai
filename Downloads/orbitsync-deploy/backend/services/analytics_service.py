"""Cross-sensor analytics for an AOI (VIIRS is the reference sensor).

How far is raw MODIS from VIIRS, and does the MODIS -> VIIRS conversion close the gap?
  raw MODIS      : the MODIS count as reported
  converted      : MODIS statistics pushed through the harmonizer (x coverage-gap factor), VIIRS-equivalent scale
  VIIRS          : the reference
The harmonised series itself equals real VIIRS wherever VIIRS observed, so it cannot be used to judge the conversion;
the converted series (c_cnt / c_frp) is stored for exactly this purpose.
"""
import numpy as np
import pandas as pd

from services.calendar_stats import _f
from services.data_store import store
from services.series import aoi_daily


def build(aoi, start=None, end=None):
    d0, d1 = store.clamp_range(start, end)
    ser = aoi_daily(aoi)
    idx = np.arange(d0, d1 + 1)
    # Reference = what SNPP actually detected (the harmonised value equals the raw SNPP value on days SNPP observed, nominal = 1).
    # The conversion is validated against this series on days SNPP actually observed only.
    vobs = (store.n_v_day[idx] > 0)
    df = pd.DataFrame({"date": pd.to_datetime([str(store.date_of(i)) for i in idx]),
                       "m": ser["m_cnt"][idx], "v": ser["v_cnt"][idx], "h": ser["h_cnt"][idx], "c": ser["c_cnt"][idx],
                       "mf": ser["m_frp"][idx], "vf": ser["v_frp"][idx], "hf": ser["h_frp"][idx], "cf": ser["c_frp"][idx],
                       "ref": np.where(vobs, ser["h_cnt"][idx], 0.0), "conv_obs": np.where(vobs, ser["c_cnt"][idx], 0.0),
                       "mod_obs": np.where(vobs, ser["m_cnt"][idx], 0.0), "vobs": vobs.astype(int)})
    df["wk"] = (np.arange(len(df)) // 7)
    wk = df.groupby("wk").agg(date=("date", "first"), m=("m", "sum"), v=("v", "sum"), h=("h", "sum"), c=("c", "sum"),
                              mf=("mf", "sum"), vf=("vf", "sum"), hf=("hf", "sum"), cf=("cf", "sum"), n=("m", "size"),
                              ref=("ref", "sum"), conv_obs=("conv_obs", "sum"), mod_obs=("mod_obs", "sum"), vdays=("vobs", "sum"))
    wk = wk[wk["n"] == 7] if (wk["n"] == 7).any() else wk          # drop the partial last week when possible
    wk["full_viirs"] = wk["vdays"] == wk["n"]                       # every day of the week observed by VIIRS -> usable for validation
    weekly = []
    for r in wk.itertuples():
        w = {"week": str(r.date.date()), "modis": _f(r.m, 0), "viirs": _f(r.v, 0), "harmonized": _f(r.h, 1),
             "converted": _f(r.c, 1),
             "modis_frp": _f(r.mf, 0), "viirs_frp": _f(r.vf, 0), "harmonized_frp": _f(r.hf, 0), "converted_frp": _f(r.cf, 0),
             "ratio": _f(r.v / r.m, 2) if r.m > 0 else None,
             # validation series (reference scale, VIIRS-observed weeks only)
             "validation_week": bool(r.full_viirs and r.ref > 0),
             "actual_viirs_ref": _f(r.ref, 1) if r.full_viirs else None,
             "predicted_ref": _f(r.conv_obs, 1) if r.full_viirs else None,
             "raw_modis_obs": _f(r.mod_obs, 0) if r.full_viirs else None}
        if w["validation_week"]:
            w["error"] = _f(r.conv_obs - r.ref, 1)
            w["error_pct"] = _f(100 * (r.conv_obs - r.ref) / r.ref, 1)
            w["raw_error_pct"] = _f(100 * (r.mod_obs - r.ref) / r.ref, 1)
        else:
            w["error"] = w["error_pct"] = w["raw_error_pct"] = None
        weekly.append(w)
    out = {"weekly": weekly, "reference": "viirs",
           "range": {"start": str(store.date_of(d0)), "end": str(store.date_of(d1))},
           "scale_note": ("Validation compares MODIS converted to the VIIRS scale with what VIIRS actually detected, both expressed as "
                          "SNPP-equivalent detections (1 unit = one Suomi-NPP detection), on weeks fully "
                          "observed by VIIRS.")}

    ok = (wk["full_viirs"] & (wk["ref"] > 0)).to_numpy()
    vv = wk["ref"].to_numpy()
    if ok.sum() >= 3:
        cc, mm = wk["conv_obs"].to_numpy(), wk["mod_obs"].to_numpy()

        def pct_err(x):
            return float(np.median(np.abs(x[ok] - vv[ok]) / vv[ok]) * 100)

        def corr(x):
            return float(np.corrcoef(x[ok], vv[ok])[0, 1]) if np.std(x[ok]) > 0 and np.std(vv[ok]) > 0 else None
        res = cc[ok] - vv[ok]
        ss_tot = float(((vv[ok] - vv[ok].mean()) ** 2).sum())
        out["aoi_prediction_metrics"] = {                 # same definitions as the model table, computed on THIS AOI's weekly totals
            "weeks": int(ok.sum()),
            "mae_per_week": _f(np.abs(res).mean(), 1),
            "median_abs_pct_error": _f(pct_err(cc), 1),
            "bias_pct": _f(100 * res.sum() / vv[ok].sum(), 1),
            "r2": _f(1 - float((res ** 2).sum()) / ss_tot, 3) if ss_tot > 0 else None,
            "r": _f(corr(cc), 3),
            "within_25pct_share": _f(100 * float((np.abs(res) / vv[ok] <= 0.25).mean()), 0),
            "mean_weekly_actual_viirs": _f(vv[ok].mean(), 1)}
        out["agreement_with_viirs"] = {
            "weeks": int(ok.sum()),
            "raw_modis": {"median_abs_pct_diff": _f(pct_err(mm), 1), "r": _f(corr(mm), 3), "total_ratio": _f(mm[ok].sum() / vv[ok].sum(), 3)},
            "converted": {"median_abs_pct_diff": _f(pct_err(cc), 1), "r": _f(corr(cc), 3), "total_ratio": _f(cc[ok].sum() / vv[ok].sum(), 3)},
        }
    df["ym"] = df["date"].dt.to_period("M")
    out["monthly_ratio"] = [{"month": ym.strftime("%b %Y"), "modis": _f(g.m.sum(), 0), "viirs": _f(g.v.sum(), 0),
                             "harmonized": _f(g.h.sum(), 0), "converted": _f(g.c.sum(), 0),
                             "ratio": _f(g.v.sum() / g.m.sum(), 2) if g.m.sum() > 0 else None}
                            for ym, g in df.groupby("ym")]
    out["constellation"] = {"modis_platforms": [int(store.n_m_day[d0:d1 + 1].min()), int(store.n_m_day[d0:d1 + 1].max())],
                            "viirs_platforms": [int(store.n_v_day[d0:d1 + 1].min()), int(store.n_v_day[d0:d1 + 1].max())]}
    out["model"] = store.metrics.get("harmonizer", {})
    out["risk_model"] = store.metrics.get("risk", {})
    return out
