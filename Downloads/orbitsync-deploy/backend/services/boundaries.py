"""Country and state/province boundaries (Natural Earth) used as selectable AOIs.

* `python scripts/fetch_boundaries.py`  (or simply starting the backend with internet access) downloads Natural Earth
  admin-0 countries (110m) and admin-1 states/provinces (50m), simplifies the outlines (0.03 deg, far finer than the
  0.25 deg data grid) and stores them in data/boundaries/regions.json (~1-4 MB).
* If the file is missing and the download fails (offline), a built-in list of APPROXIMATE bounding boxes for ~50 major
  countries is offered instead, clearly labelled "(approx. box)".

Region ids:   country  "IND"        state/province  "IND:IN-PB"
"""
import json
import threading
import urllib.request

import numpy as np

import config as cfg

DATA_DIR = cfg.ROOT / "data" / "boundaries"
FILE = DATA_DIR / "regions.json"
SIMPLIFY_DEG = 0.03
_BASE = "nvkelso/natural-earth-vector"
COUNTRY_URLS = [
    f"https://raw.githubusercontent.com/{_BASE}/master/geojson/ne_110m_admin_0_countries.geojson",
    f"https://cdn.jsdelivr.net/gh/{_BASE}@master/geojson/ne_110m_admin_0_countries.geojson",
]
STATE_URLS = [
    f"https://raw.githubusercontent.com/{_BASE}/master/geojson/ne_50m_admin_1_states_provinces.geojson",
    f"https://cdn.jsdelivr.net/gh/{_BASE}@master/geojson/ne_50m_admin_1_states_provinces.geojson",
]

# [south, west, north, east] - approximate, used only when the real boundaries could not be downloaded
FALLBACK = {
    "IND": ("India", [6.7, 68.1, 35.7, 97.4]), "PAK": ("Pakistan", [23.6, 60.9, 37.1, 77.8]),
    "BGD": ("Bangladesh", [20.6, 88.0, 26.6, 92.7]), "NPL": ("Nepal", [26.3, 80.0, 30.4, 88.2]),
    "LKA": ("Sri Lanka", [5.9, 79.5, 9.9, 81.9]), "MMR": ("Myanmar", [9.6, 92.2, 28.5, 101.2]),
    "THA": ("Thailand", [5.6, 97.3, 20.5, 105.6]), "VNM": ("Vietnam", [8.4, 102.1, 23.4, 109.5]),
    "LAO": ("Laos", [13.9, 100.1, 22.5, 107.7]), "KHM": ("Cambodia", [10.4, 102.3, 14.7, 107.6]),
    "IDN": ("Indonesia", [-11.0, 95.0, 6.1, 141.0]), "MYS": ("Malaysia", [0.8, 99.6, 7.4, 119.3]),
    "PHL": ("Philippines", [4.6, 116.9, 21.2, 126.6]), "CHN": ("China", [18.2, 73.5, 53.6, 134.8]),
    "MNG": ("Mongolia", [41.6, 87.7, 52.2, 119.9]), "KAZ": ("Kazakhstan", [40.6, 46.5, 55.5, 87.4]),
    "RUS": ("Russia", [41.2, 19.6, 77.7, 180.0]), "UKR": ("Ukraine", [44.4, 22.1, 52.4, 40.2]),
    "TUR": ("Turkey", [35.8, 26.0, 42.1, 44.8]), "IRN": ("Iran", [25.1, 44.0, 39.8, 63.3]),
    "AFG": ("Afghanistan", [29.4, 60.5, 38.5, 74.9]), "AUS": ("Australia", [-43.7, 113.2, -10.7, 153.6]),
    "NZL": ("New Zealand", [-47.3, 166.4, -34.4, 178.6]), "USA": ("United States (contiguous)", [24.5, -125.0, 49.4, -66.9]),
    "CAN": ("Canada", [41.7, -141.0, 83.1, -52.6]), "MEX": ("Mexico", [14.5, -118.4, 32.7, -86.7]),
    "BRA": ("Brazil", [-33.8, -74.0, 5.3, -34.8]), "ARG": ("Argentina", [-55.1, -73.6, -21.8, -53.6]),
    "BOL": ("Bolivia", [-22.9, -69.6, -9.7, -57.5]), "PER": ("Peru", [-18.4, -81.3, 0.0, -68.7]),
    "COL": ("Colombia", [-4.2, -79.0, 12.5, -66.9]), "VEN": ("Venezuela", [0.6, -73.4, 12.2, -59.8]),
    "CHL": ("Chile", [-55.9, -75.6, -17.5, -66.4]), "PRY": ("Paraguay", [-27.6, -62.6, -19.3, -54.3]),
    "ZAF": ("South Africa", [-34.8, 16.5, -22.1, 32.9]), "COD": ("DR Congo", [-13.5, 12.2, 5.4, 31.3]),
    "AGO": ("Angola", [-18.0, 11.7, -4.4, 24.1]), "ZMB": ("Zambia", [-18.1, 22.0, -8.2, 33.7]),
    "MOZ": ("Mozambique", [-26.9, 30.2, -10.5, 40.8]), "TZA": ("Tanzania", [-11.8, 29.3, -1.0, 40.5]),
    "NGA": ("Nigeria", [4.3, 2.7, 13.9, 14.7]), "ETH": ("Ethiopia", [3.4, 33.0, 14.9, 48.0]),
    "SDN": ("Sudan", [8.7, 21.8, 22.2, 38.6]), "ESP": ("Spain", [35.9, -9.4, 43.8, 3.4]),
    "PRT": ("Portugal", [36.9, -9.5, 42.2, -6.2]), "FRA": ("France", [41.3, -5.2, 51.1, 9.6]),
    "ITA": ("Italy", [36.6, 6.6, 47.1, 18.5]), "GRC": ("Greece", [34.8, 19.4, 41.7, 29.7]),
}

_lock = threading.Lock()
_db = None
_tried_fetch = False


# ------------------------------------------------------------------ geometry helpers
def rdp(points, eps):
    """Iterative Ramer-Douglas-Peucker on an (n,2) array [x, y]."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < 4:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        seg = pts[i + 1:j]
        d = b - a
        L = float(np.hypot(d[0], d[1]))
        if L == 0:
            dist = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            dist = np.abs(d[0] * (seg[:, 1] - a[1]) - d[1] * (seg[:, 0] - a[0])) / L
        k = int(dist.argmax())
        if dist[k] > eps:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return pts[keep]


def _ring_area(r):  # planar, degrees^2 (only used to rank rings)
    x = np.array([p[1] for p in r])
    y = np.array([p[0] for p in r])
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) / 2.0


def _rings_from_geometry(geom):
    """GeoJSON Polygon/MultiPolygon -> list of simplified rings, each a list of [lat, lon]."""
    if not geom:
        return []
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]] if geom["type"] == "Polygon" else []
    out = []
    for poly in polys:
        for ring in poly:
            s = rdp(np.asarray(ring, dtype=float)[:, :2], SIMPLIFY_DEG)
            if len(s) >= 4:
                out.append([[round(float(p[1]), 3), round(float(p[0]), 3)] for p in s[:-1]])
    if not out:
        return []
    biggest = max(out, key=_ring_area)
    keep = []
    for r in out:
        lat = [p[0] for p in r]
        lon = [p[1] for p in r]
        if r is biggest or max(max(lat) - min(lat), max(lon) - min(lon)) >= 0.08:
            keep.append(r)
    return keep


def _bboxes(rings):
    allr = [p for r in rings for p in r]
    lat = [p[0] for p in allr]
    lon = [p[1] for p in allr]
    full = [min(lat), min(lon), max(lat), max(lon)]
    # "fit" box ignores tiny far-away pieces (Aleutians over the antimeridian, overseas islands)
    big = max(_ring_area(r) for r in rings)
    main = [r for r in rings if _ring_area(r) >= 0.1 * big] or rings
    ml = [p[0] for r in main for p in r]
    mo = [p[1] for r in main for p in r]
    fit = [min(ml), min(mo), max(ml), max(mo)]
    return full, fit


def _entry(rid, name, geom):
    rings = _rings_from_geometry(geom)
    if not rings:
        return None
    full, fit = _bboxes(rings)
    return {"id": rid, "name": name, "bbox": full, "fit_bbox": fit, "rings": rings}


# ------------------------------------------------------------------ download + build
def _download(urls, timeout):
    last = None
    for u in urls:
        try:
            with urllib.request.urlopen(u, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8")), u
        except Exception as e:  # noqa: BLE001 - report and try the next mirror
            last = f"{u}: {e}"
    raise RuntimeError(f"download failed ({last})")


def _lower(props):
    return {k.lower(): v for k, v in (props or {}).items()}


def build(country_urls=None, state_urls=None, out_file=None, log=print):
    """Download + simplify + write regions.json. Countries are required, states optional."""
    out_file = out_file or FILE
    gj, used = _download(country_urls or COUNTRY_URLS, 30)
    log(f"countries: {len(gj['features'])} features from {used}")
    countries = {}
    for f in gj["features"]:
        p = _lower(f.get("properties"))
        code = p.get("adm0_a3") or p.get("iso_a3")
        name = p.get("name") or p.get("admin")
        if not code or code in ("-99", "ATA") or not name:
            continue
        e = _entry(code, name, f.get("geometry"))
        if e:
            countries[code] = e
    states = {}
    try:
        sg, used = _download(state_urls or STATE_URLS, 120)
        log(f"states/provinces: {len(sg['features'])} features from {used}")
        seen = set()
        for f in sg["features"]:
            p = _lower(f.get("properties"))
            code = p.get("adm0_a3")
            name = p.get("name")
            sid = p.get("iso_3166_2") or p.get("adm1_code") or name
            if not code or not name or code not in countries:
                continue
            sid = str(sid)
            if (code, sid) in seen:
                sid = f"{sid}~{len(seen)}"
            seen.add((code, sid))
            e = _entry(f"{code}:{sid}", name, f.get("geometry"))
            if e:
                states.setdefault(code, []).append(e)
        for lst in states.values():
            lst.sort(key=lambda s: s["name"])
    except Exception as e:  # noqa: BLE001
        log(f"states/provinces not available ({e}); countries only")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"version": 1, "source": "Natural Earth", "countries": countries, "states": states}))
    log(f"wrote {out_file} ({len(countries)} countries, {sum(len(v) for v in states.values())} states)")
    return len(countries)


def load(auto_fetch=True, log=print):
    """Load regions.json (downloading it on first use if possible). Idempotent."""
    global _db, _tried_fetch
    with _lock:
        if _db is not None:
            return _db
        if not FILE.exists() and auto_fetch and not _tried_fetch:
            _tried_fetch = True
            log("[boundaries] regions.json missing - trying to download Natural Earth boundaries ...")
            try:
                build(log=log)
            except Exception as e:  # noqa: BLE001
                log(f"[boundaries] download failed: {e}\n[boundaries] using approximate bounding boxes for ~50 countries. "
                    "Run `python scripts/fetch_boundaries.py` with internet access for exact borders.")
        if FILE.exists():
            _db = json.loads(FILE.read_text())
            _db["_exact"] = True
        else:
            _db = {"countries": {}, "states": {}, "_exact": False}
        return _db


def reset():
    global _db, _tried_fetch
    with _lock:
        _db = None
        _tried_fetch = False


# ------------------------------------------------------------------ queries
def status():
    db = load()
    if db["_exact"]:
        return {"source": "Natural Earth boundaries", "exact": True, "countries": len(db["countries"]),
                "states": sum(len(v) for v in db["states"].values())}
    return {"source": "approximate bounding boxes", "exact": False, "countries": len(FALLBACK), "states": 0}


def list_countries():
    db = load()
    if db["_exact"]:
        rows = [{"id": c["id"], "name": c["name"], "bbox": c["fit_bbox"], "states": len(db["states"].get(c["id"], []))}
                for c in db["countries"].values()]
    else:
        rows = [{"id": k, "name": f"{v[0]} (approx. box)", "bbox": v[1], "states": 0} for k, v in FALLBACK.items()]
    return sorted(rows, key=lambda r: r["name"])


def list_states(country_id):
    db = load()
    return [{"id": s["id"], "name": s["name"], "bbox": s["fit_bbox"]} for s in db["states"].get(country_id, [])]


def get_region(region_id):
    """dict(id, name, bbox, fit_bbox, rings) or None. Fallback regions have no rings (bbox only)."""
    db = load()
    if db["_exact"]:
        if ":" in region_id:
            for s in db["states"].get(region_id.split(":")[0], []):
                if s["id"] == region_id:
                    return s
            return None
        return db["countries"].get(region_id)
    if region_id in FALLBACK:
        name, bb = FALLBACK[region_id]
        return {"id": region_id, "name": f"{name} (approx. box)", "bbox": bb, "fit_bbox": bb, "rings": []}
    return None
