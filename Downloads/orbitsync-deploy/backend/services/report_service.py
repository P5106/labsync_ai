"""Downloadable regional report: one self-contained HTML file (inline SVG map + charts, print-ready for PDF).

Contents: regional fire statistics, sensor comparison (raw MODIS vs raw VIIRS vs harmonised, per satellite), confidence
split, intensity (FRP), critical periods, anomalies, a map of the window, the data-processing summary and the limitations.
No third-party dependency: charts are plain SVG strings, so the file also opens offline and prints cleanly to PDF.
"""
import json
from datetime import datetime, timezone
from html import escape as E

import numpy as np

import config as cfg
from services import calendar_stats, sensor_service
from services.data_store import store
from services.sensor_store import CONFIDENCE_DEFINITIONS, sensors
from services.series import aoi_rows

PLAT_COLORS = {"terra": "#fb923c", "aqua": "#f59e0b", "snpp": "#a3e635"}


def _n(v, d=0):
    if v is None:
        return "&mdash;"
    v = float(v)
    return f"{v:,.{d}f}"


def _fire_color(t):
    stops = [(0.0, (253, 224, 71)), (0.35, (249, 115, 22)), (0.7, (220, 38, 38)), (1.0, (127, 29, 29))]
    t = max(0.0, min(1.0, t))
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return "rgb(%d,%d,%d)" % tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
    return "rgb(127,29,29)"


# ------------------------------------------------------------------ SVG pieces
def _map_svg(aoi, d0, d1, width=640):
    rows = aoi_rows(aoi, d0, d1)
    s, w, n, e = aoi.bbox
    kx = np.cos(np.radians((s + n) / 2))
    height = int(max(180, min(520, width * (n - s) / max((e - w) * kx, 1e-6))))
    sx = lambda lon: (lon - w) / max(e - w, 1e-9) * width           # noqa: E731
    sy = lambda lat: (n - lat) / max(n - s, 1e-9) * height          # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Map of harmonized detections">',
             f'<rect width="{width}" height="{height}" fill="#0b1220"/>']
    if len(rows):
        cell = store.cell[rows].astype(np.int64)
        uniq, inv = np.unique(cell, return_inverse=True)
        val = np.bincount(inv, weights=store.h_cnt[rows].astype(np.float64))
        mx = float(val.max()) or 1.0
        for c, v in zip(uniq, val):
            if v <= 0:
                continue
            la = -90.0 + (c // cfg.N_LON) * cfg.CELL_DEG
            lo = -180.0 + (c % cfg.N_LON) * cfg.CELL_DEG
            t = np.log1p(v) / np.log1p(mx)
            parts.append(f'<rect x="{sx(lo):.1f}" y="{sy(la + cfg.CELL_DEG):.1f}" width="{cfg.CELL_DEG / (e - w) * width + 0.4:.1f}" '
                         f'height="{cfg.CELL_DEG / (n - s) * height + 0.4:.1f}" fill="{_fire_color(t)}"/>')
    if aoi.rings:
        for r in aoi.rings:
            pts = " ".join(f"{sx(p[1]):.1f},{sy(p[0]):.1f}" for p in r)
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="5 3"/>')
    else:
        parts.append(f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" fill="none" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="5 3"/>')
    parts.append("</svg>")
    return "".join(parts)


def _line_svg(daily, crit, width=640, height=190):
    if not daily:
        return ""
    vals = np.array([d["harmonized"] or 0 for d in daily], dtype=float)
    tm7 = np.array([d["tm7"] or 0 for d in daily], dtype=float)
    mx = float(max(vals.max(), 1.0))
    nd = len(daily)
    px = lambda i: 38 + i / max(nd - 1, 1) * (width - 46)           # noqa: E731
    py = lambda v: height - 24 - v / mx * (height - 38)             # noqa: E731
    idx = {d["date"]: i for i, d in enumerate(daily)}
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Daily harmonized detections">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>']
    for c in crit:
        a, b = idx.get(c["start"]), idx.get(c["end"])
        if a is None and b is None:
            continue
        a = 0 if a is None else a
        b = nd - 1 if b is None else b
        out.append(f'<rect x="{px(a):.1f}" y="8" width="{max(px(b) - px(a), 1.5):.1f}" height="{height - 32}" fill="#fecaca" opacity="0.7"/>')
    for k in range(5):
        v = mx * k / 4
        out.append(f'<line x1="38" x2="{width - 8}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e2e8f0"/>'
                   f'<text x="34" y="{py(v) + 3:.1f}" font-size="8.5" text-anchor="end" fill="#64748b">{v:,.0f}</text>')
    out.append('<polyline fill="none" stroke="#fdba74" stroke-width="1" points="%s"/>' % " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals)))
    out.append('<polyline fill="none" stroke="#dc2626" stroke-width="1.8" points="%s"/>' % " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(tm7)))
    for i in sorted({0, nd // 4, nd // 2, 3 * nd // 4, nd - 1}):
        out.append(f'<text x="{px(i):.1f}" y="{height - 8}" font-size="8.5" text-anchor="middle" fill="#64748b">{daily[i]["date"]}</text>')
    out.append("</svg>")
    return "".join(out)


def _stack_svg(monthly, width=640, height=200):
    if not monthly:
        return ""
    keys = [p["key"] for p in sensor_service.PLATFORMS]
    tot = [sum(m["counts"][k] for k in keys) for m in monthly]
    mx = float(max(max(tot), 1))
    bw = (width - 50) / len(monthly)
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Monthly detections by satellite">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>']
    for i, m in enumerate(monthly):
        y = height - 26
        for k in keys:
            h = m["counts"][k] / mx * (height - 40)
            if h <= 0:
                continue
            y -= h
            out.append(f'<rect x="{42 + i * bw + 1:.1f}" y="{y:.1f}" width="{max(bw - 2, 1):.1f}" height="{h:.1f}" fill="{PLAT_COLORS[k]}"/>')
        if len(monthly) <= 14 or i % 3 == 0:
            out.append(f'<text x="{42 + i * bw + bw / 2:.1f}" y="{height - 10}" font-size="8" text-anchor="middle" fill="#64748b">{m["month"][2:]}</text>')
    out.append(f'<text x="38" y="14" font-size="8.5" text-anchor="end" fill="#64748b">{mx:,.0f}</text></svg>')
    return "".join(out)


# ------------------------------------------------------------------ report
def build_html(aoi, start=None, end=None):
    d0, d1 = store.clamp_range(start, end)
    summ = calendar_stats.build_summary(aoi, start, end)
    name = aoi.name or "Custom area"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rng = f'{store.date_of(d0)} &rarr; {store.date_of(d1)}'
    css = """body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#0f172a;max-width:860px;margin:24px auto;padding:0 20px;line-height:1.45;font-size:13px}
h1{font-size:22px;margin:0}h2{font-size:15px;border-bottom:2px solid #f97316;padding-bottom:3px;margin-top:26px}
.sub{color:#475569;font-size:12px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}
.tile{border:1px solid #e2e8f0;border-radius:8px;padding:8px}.tile b{display:block;font-size:17px;color:#c2410c}.tile span{font-size:10px;color:#64748b;text-transform:uppercase}
table{border-collapse:collapse;width:100%;font-size:11.5px;margin:6px 0}th,td{border-bottom:1px solid #e2e8f0;padding:4px 6px;text-align:right}th:first-child,td:first-child{text-align:left}
th{background:#f8fafc;color:#475569}.note{background:#fff7ed;border:1px solid #fed7aa;border-radius:8px;padding:8px 10px;font-size:11.5px;margin:8px 0}
.leg span{display:inline-block;margin-right:12px;font-size:11px}.leg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
@media print{body{margin:0;max-width:none}h2{break-after:avoid}svg,table{break-inside:avoid}}"""
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Regional fire report - {E(name)}</title>"
         f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{css}</style></head><body>",
         f"<h1>Regional fire report &mdash; {E(name)}</h1>",
         f"<div class='sub'>Window {rng} &middot; area {_n(aoi.area_km2())} km&sup2; &middot; generated {now} by Pyronix "
         "(NASA FIRMS MODIS &amp; VIIRS active-fire detections)</div>"]
    if summ.get("no_data"):
        h.append(f"<p class='note'>{E(summ.get('message', 'No detections in this area.'))}</p></body></html>")
        return "".join(h)
    st = summ["stats"]
    h.append("<div class='note'><b>How to read the numbers.</b> &ldquo;Harmonized&rdquo; values are SNPP-equivalent detections "
             "(1 unit = one Suomi-NPP detection). VIIRS Suomi-NPP (375 m) is the reference sensor; where only MODIS (1 km) observed, MODIS is "
             "converted to the VIIRS scale by an ML model whose output is an <b>estimate</b>, not a VIIRS measurement. "
             "Raw MODIS and raw VIIRS counts cannot be compared or added directly.</div>")
    h.append("<div class='grid'>"
             f"<div class='tile'><span>Harmonized detections</span><b>{_n(st['total_harmonized'])}</b></div>"
             f"<div class='tile'><span>Peak day</span><b>{_n(st['peak_value'])}</b>{E(str(st['peak_day']))}</div>"
             f"<div class='tile'><span>Critical days</span><b>{st['critical_days']}</b>{st['fire_days']} days with fire</div>"
             f"<div class='tile'><span>Total FRP</span><b>{_n(st['total_frp_mw'])} MW</b>mean {_n(st['mean_frp_per_detection'], 1)} MW/detection</div></div>")

    h.append("<h2>1. Where the fire was</h2>" + _map_svg(aoi, d0, d1) +
             "<div class='sub'>Harmonized detections per 0.25&deg; cell over the window, log colour scale (yellow &rarr; dark red). Dashed outline = area of interest.</div>")
    h.append("<h2>2. When it burned</h2>" + _line_svg(summ["daily"], summ["critical_periods"]) +
             "<div class='sub'>Daily harmonized detections (light) and trailing 7-day mean (red). Shaded = critical periods (7-day mean &ge; the area's own 90th percentile).</div>")
    h.append("<table><tr><th>Month</th><th>Harmonized</th><th>Raw MODIS</th><th>Raw VIIRS</th><th>FRP (MW)</th><th>Peak day</th><th>Critical days</th></tr>")
    for m in summ["monthly"]:
        h.append(f"<tr><td>{E(m['month'])}{'*' if m['partial'] else ''}</td><td>{_n(m['harmonized'])}</td><td>{_n(m['modis'])}</td><td>{_n(m['viirs'])}</td>"
                 f"<td>{_n(m['frp'])}</td><td>{E(m['peak_day'])}</td><td>{m['critical_days']}</td></tr>")
    h.append("</table><div class='sub'>* partial month inside the window.</div>")

    h.append("<h2>3. Critical periods and unusual conditions</h2>")
    if summ["critical_periods"]:
        h.append("<table><tr><th>Start</th><th>End</th><th>Days</th><th>Peak day</th><th>Total</th><th>FRP (MW)</th></tr>")
        for c in summ["critical_periods"]:
            h.append(f"<tr><td>{c['start']}</td><td>{c['end']}</td><td>{c['days']}</td><td>{c['peak_day']}</td><td>{_n(c['total'])}</td><td>{_n(c['frp_total_mw'])}</td></tr>")
        h.append("</table>")
    else:
        h.append("<p>No critical period reached the threshold.</p>")
    if summ["anomalies"]:
        h.append("<div class='sub'>Strongest anomalies vs " + E(summ["thresholds"]["baseline_kind"]) + ": " +
                 ", ".join(f"{a['date']} (z={a['z']})" for a in summ["anomalies"][:6]) + "</div>")

    h.append("<h2>4. Sensor comparison</h2>")
    h.append("<table><tr><th>View</th><th>Detections</th><th>Note</th></tr>"
             f"<tr><td>Raw MODIS (Terra+Aqua, 1 km)</td><td>{_n(st['total_modis_raw'])}</td><td>not directly comparable to VIIRS</td></tr>"
             f"<tr><td>Raw VIIRS (375 m)</td><td>{_n(st['total_viirs_raw'])}</td><td>reference sensor</td></tr>"
             f"<tr><td><b>Harmonized (VIIRS-equivalent)</b></td><td><b>{_n(st['total_harmonized'])}</b></td>"
             f"<td>{st['converted_days']} of {summ['range']['days']} days are ML-converted MODIS</td></tr></table>")
    if sensors.loaded:
        bd = sensor_service.aoi_breakdown(aoi, start, end)
        h.append(_stack_svg(bd["monthly"]) + "<div class='leg'>" +
                 "".join(f"<span><i style='background:{PLAT_COLORS[p['key']]}'></i>{p['name']}</span>" for p in bd["platforms"]) + "</div>")
        h.append("<table><tr><th>Satellite</th><th>Resolution</th><th>Detections</th><th>Share</th><th>FRP (MW)</th><th>Mean FRP</th><th>High conf.</th><th>Night</th></tr>")
        for p in bd["platforms"]:
            if not p["available"]:
                h.append(f"<tr><td>{p['name']}</td><td>{p['res_m']} m</td><td colspan='6' style='text-align:left;color:#94a3b8'>no detections in the loaded archive</td></tr>")
                continue
            h.append(f"<tr><td>{p['name']}</td><td>{p['res_m']} m</td><td>{_n(p['detections'])}</td><td>{_n(p['share_pct'], 1)}%</td><td>{_n(p['frp_total_mw'])}</td>"
                     f"<td>{_n(p['frp_mean_mw'], 1)}</td><td>{_n(p['high_share_pct'], 1)}%</td><td>{_n(p['night_share_pct'], 1)}%</td></tr>")
        h.append("</table>")
        h.append("<h2>5. Confidence (as reported by each sensor)</h2><table><tr><th>Sensor</th><th>Scale</th><th>Detections kept</th><th>High</th><th>Nominal</th></tr>")
        for fam in ("MODIS", "VIIRS"):
            c = bd["confidence"][fam]
            h.append(f"<tr><td>{fam}</td><td style='text-align:left'>{E(CONFIDENCE_DEFINITIONS[fam]['scale'])}; high = {E(CONFIDENCE_DEFINITIONS[fam]['high'])}</td>"
                     f"<td>{_n(c['detections'])}</td><td>{_n(c['high'])} ({_n(c['high_share_pct'], 1)}%)</td><td>{_n(c['nominal'])}</td></tr>")
        h.append("</table><div class='note'>" + E(CONFIDENCE_DEFINITIONS["note"]) + " Low-confidence detections are removed before analysis (MODIS &lt; 30, VIIRS 'l').</div>")
    else:
        h.append("<p class='note'>The per-satellite table is not loaded, so the satellite breakdown is omitted.</p>")

    h.append("<h2>6. Fire intensity</h2><div class='sub'>Total harmonized FRP "
             f"{_n(st['total_frp_mw'])} MW over {_n(st['total_harmonized'])} detections = {_n(st['mean_frp_per_detection'], 1)} MW per detection. "
             "Intensity can rise while the count falls (fewer but larger fires), so read counts and FRP together.</div>")

    rep = cfg.ML.PROC_DIR / "processing_report.json"
    h.append("<h2>7. Data processing</h2>")
    if rep.exists():
        r = json.loads(rep.read_text())
        t = r["totals"]
        dup = "not recorded for this archive" if t["duplicates_removed"] is None else f"{_n(t['duplicates_removed'])} exact duplicates removed"
        h.append(f"<div class='sub'>Archive: {_n(t['rows_downloaded'])} detections downloaded &rarr; {_n(t['rows_kept'])} kept after quality filtering "
                 f"({_n(t['removed_in_total'])} removed in total; {dup}). Duplicate rule: {E(r['duplicate_rule']['text'])}</div>")
    h.append("<h2>8. Limitations</h2><ul class='sub'>"
             "<li>Aggregation is per 0.25&deg; cell and day; individual hotspot times and coordinates are not part of this report.</li>"
             "<li>MODIS&rarr;VIIRS conversion is a statistical estimate and is imperfect; regional totals can deviate.</li>"
             "<li>Detections are thermal anomalies, not confirmed wildfires (agricultural burns and other heat sources are included).</li>"
             "<li>Satellites can miss fires under cloud or between overpasses; absence of detections is not proof of no fire.</li></ul>"
             "</body></html>")
    return "".join(h)
