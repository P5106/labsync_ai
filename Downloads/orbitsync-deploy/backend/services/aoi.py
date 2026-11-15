"""Area-of-interest handling: bbox or polygon -> boolean mask over table rows."""
import math

import numpy as np

import config as cfg

HALF = cfg.CELL_DEG / 2.0


class AOIError(ValueError):
    pass


class AOI:
    """kind: 'bbox' | 'polygon' | 'region' (administrative boundary, resolved server-side from an id).

    `rings` is a list of closed rings [(lat, lon), ...]; membership uses the even-odd rule across ALL rings, so
    multi-part countries (islands) and holes work without extra bookkeeping.
    """

    def __init__(self, kind, bbox, rings=None, name=None, region_id=None):
        self.kind = kind
        self.bbox = bbox            # [south, west, north, east] - true extent (used to pre-filter cells)
        self.rings = rings          # list of rings or None
        self.name = name
        self.region_id = region_id

    def key(self):
        if self.region_id:
            return ("region", self.region_id)
        return (self.kind, tuple(round(x, 4) for x in self.bbox),
                tuple(tuple((round(a, 4), round(b, 4)) for a, b in r) for r in self.rings) if self.rings else None)

    # --------------------------------------------------------------- parse
    @staticmethod
    def from_dict(d):
        if not isinstance(d, dict):
            raise AOIError("aoi must be an object")
        kind = d.get("type", "bbox")
        name = d.get("name")
        if kind == "bbox":
            bb = d.get("bbox")
            if not bb or len(bb) != 4:
                raise AOIError("bbox must be [south, west, north, east]")
            s, w, n, e = [float(x) for x in bb]
            if not (-90 <= s < n <= 90):
                raise AOIError("latitudes must satisfy -90 <= south < north <= 90")
            if not (-180 <= w < e <= 180):
                raise AOIError("longitudes must satisfy -180 <= west < east <= 180 (split AOIs that cross the antimeridian)")
            return AOI("bbox", [s, w, n, e], None, name)
        if kind == "region":
            from services import boundaries
            rid = str(d.get("region_id", ""))
            reg = boundaries.get_region(rid)
            if reg is None:
                raise AOIError(f"unknown region_id {rid!r}")
            rings = [[(p[0], p[1]) for p in r] for r in reg["rings"]] or None
            return AOI("region" if rings else "bbox", list(reg["bbox"]), rings, name or reg["name"],
                       rid if rings else None)
        if kind == "polygon":
            pts = d.get("coordinates") or []
            if len(pts) < 3:
                raise AOIError("polygon needs at least 3 vertices")
            if len(pts) > cfg.MAX_POLYGON_POINTS:
                raise AOIError("polygon has too many vertices")
            poly = [(float(p[0]), float(p[1])) for p in pts]
            lats = [p[0] for p in poly]
            lons = [p[1] for p in poly]
            if min(lats) < -90 or max(lats) > 90 or min(lons) < -180 or max(lons) > 180:
                raise AOIError("polygon vertices out of range")
            return AOI("polygon", [min(lats), min(lons), max(lats), max(lons)], [poly], name)
        raise AOIError(f"unknown aoi type {kind!r}")

    # --------------------------------------------------------------- mask
    def mask(self, lat_c, lon_c):
        """Cells whose 0.25deg square overlaps the bbox; for ring-based AOIs the cell CENTRE must be inside."""
        s, w, n, e = self.bbox
        m = (lat_c + HALF >= s) & (lat_c - HALF <= n) & (lon_c + HALF >= w) & (lon_c - HALF <= e)
        if self.rings:
            idx = np.nonzero(m)[0]
            la, lo = lat_c[idx], lon_c[idx]
            inside = np.zeros(len(idx), dtype=bool)
            for ring in self.rings:
                rs = min(p[0] for p in ring); rn = max(p[0] for p in ring)
                rw = min(p[1] for p in ring); re_ = max(p[1] for p in ring)
                sub = np.nonzero((la >= rs) & (la <= rn) & (lo >= rw) & (lo <= re_))[0]   # only test points near this ring
                if len(sub):
                    inside[sub] ^= point_in_polygon(la[sub], lo[sub], ring)
            m2 = np.zeros_like(m)
            m2[idx[inside]] = True
            if not m2.any():  # smaller than a cell: fall back to the cell holding the centre
                clat, clon = self.centroid()
                m2 = (abs(lat_c - clat) <= HALF) & (abs(lon_c - clon) <= HALF)
            return m2
        return m

    def contains_points(self, lat, lon):
        if self.rings:
            inside = np.zeros(np.shape(lat), dtype=bool)
            for ring in self.rings:
                inside ^= point_in_polygon(lat, lon, ring)
            return inside
        s, w, n, e = self.bbox
        return (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)

    # --------------------------------------------------------------- misc
    def area_km2(self):
        R = 6371.0088
        s, w, n, e = self.bbox
        if not self.rings:
            return abs(math.radians(e - w) * (math.sin(math.radians(n)) - math.sin(math.radians(s)))) * R * R
        lat0 = math.radians((s + n) / 2)
        total = 0.0
        for i, ring in enumerate(self.rings):
            xy = [(math.radians(p[1]) * math.cos(lat0) * R, math.radians(p[0]) * R) for p in ring]
            a = 0.0
            for k in range(len(xy)):
                x1, y1 = xy[k]
                x2, y2 = xy[(k + 1) % len(xy)]
                a += x1 * y2 - x2 * y1
            # even-odd: a ring nested inside an odd number of other rings is a hole
            depth = sum(1 for j, o in enumerate(self.rings) if j != i and bool(point_in_polygon([ring[0][0]], [ring[0][1]], o)[0]))
            total += (-1 if depth % 2 else 1) * abs(a) / 2.0
        return max(total, 0.0)

    def centroid(self):
        s, w, n, e = self.bbox
        return [(s + n) / 2, (w + e) / 2]

    def describe(self):
        return {"type": self.kind, "bbox": self.bbox, "name": self.name, "region_id": self.region_id,
                "area_km2": round(self.area_km2(), 1), "centroid": self.centroid()}


def point_in_polygon(lat, lon, poly):
    """Vectorised even-odd ray casting. poly: list of (lat, lon)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    inside = np.zeros(lat.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        yi, xi = poly[i]
        yj, xj = poly[j]
        cond = ((yi > lat) != (yj > lat))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= cond & (lon < xint)
        j = i
    return inside
