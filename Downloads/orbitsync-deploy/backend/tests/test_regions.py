"""Boundary / region AOI tests using a synthetic Natural-Earth-style GeoJSON (no internet needed).
Run from the project root:  python -m unittest discover -s backend/tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402
from services import boundaries  # noqa: E402

# a 'country' = big square over the Amazon with a square hole + a separate island (MultiPolygon, NE property names)
OUTER = [[-70, -15], [-50, -15], [-50, 2], [-70, 2], [-70, -15]]
HOLE = [[-62, -10], [-56, -10], [-56, -4], [-62, -4], [-62, -10]]
ISLAND = [[-49.5, -15], [-48.5, -15], [-48.5, -14], [-49.5, -14], [-49.5, -15]]
COUNTRIES = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"ADMIN": "Testland", "NAME": "Testland", "ADM0_A3": "TST", "ISO_A3": "-99"},
     "geometry": {"type": "MultiPolygon", "coordinates": [[OUTER, HOLE], [ISLAND]]}},
    {"type": "Feature", "properties": {"ADMIN": "Antarctica", "NAME": "Antarctica", "ADM0_A3": "ATA"},
     "geometry": {"type": "Polygon", "coordinates": [[[0, -80], [10, -80], [10, -70], [0, -70], [0, -80]]]}}]}
STATES = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"name": "East State", "adm0_a3": "TST", "iso_3166_2": "TS-E"},
     "geometry": {"type": "Polygon", "coordinates": [[[-60, -15], [-50, -15], [-50, 2], [-60, 2], [-60, -15]]]}}]}


class RegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / "c.geojson").write_text(json.dumps(COUNTRIES))
        (cls.tmp / "s.geojson").write_text(json.dumps(STATES))
        cls._orig = boundaries.FILE
        boundaries.FILE = cls.tmp / "regions.json"
        boundaries.reset()
        boundaries.build([(cls.tmp / "c.geojson").as_uri()], [(cls.tmp / "s.geojson").as_uri()], log=lambda *_: None)
        boundaries.reset()
        cls.c = create_app().test_client()

    @classmethod
    def tearDownClass(cls):
        boundaries.FILE = cls._orig
        boundaries.reset()

    def summary(self, aoi):
        return self.c.post("/api/aoi/summary", json={"aoi": aoi}).json

    def test_country_list_and_states(self):
        j = self.c.get("/api/regions/countries").json
        self.assertTrue(j["status"]["exact"])
        ids = [x["id"] for x in j["countries"]]
        self.assertIn("TST", ids)
        self.assertNotIn("ATA", ids)                     # Antarctica is dropped
        self.assertEqual(self.c.get("/api/regions/TST/states").json["states"][0]["id"], "TST:TS-E")

    def test_geometry_endpoint(self):
        j = self.c.get("/api/regions/TST/geometry").json
        self.assertEqual(len(j["rings"]), 3)             # outer + hole + island
        self.assertEqual(self.c.get("/api/regions/NOPE/geometry").status_code, 404)

    def test_hole_and_island_are_respected(self):
        full = self.summary({"type": "bbox", "bbox": [-15, -70, 2, -50]})["stats"]["total_harmonized"]
        reg = self.summary({"type": "region", "region_id": "TST"})
        self.assertFalse(reg["no_data"])
        self.assertLess(reg["stats"]["total_harmonized"], full)                      # hole removed
        solid = self.summary({"type": "polygon", "coordinates": [[p[1], p[0]] for p in OUTER[:-1]]})
        self.assertLess(reg["stats"]["total_harmonized"], solid["stats"]["total_harmonized"])
        self.assertAlmostEqual(reg["aoi"]["area_km2"] / solid["aoi"]["area_km2"], 1 - 36 / 340, delta=0.05)

    def test_state_is_subset_of_country(self):
        a = self.summary({"type": "region", "region_id": "TST"})["stats"]["total_harmonized"]
        b = self.summary({"type": "region", "region_id": "TST:TS-E"})["stats"]["total_harmonized"]
        self.assertTrue(0 < b < a)

    def test_unknown_region_is_400(self):
        r = self.c.post("/api/aoi/summary", json={"aoi": {"type": "region", "region_id": "ZZZ"}})
        self.assertEqual(r.status_code, 400)

    def test_export_with_region(self):
        r = self.c.post("/api/export/csv", json={"aoi": {"type": "region", "region_id": "TST"}, "start": "2025-08-01", "end": "2025-08-05"})
        self.assertEqual(len(r.data.decode().strip().splitlines()), 6)


class FallbackTests(unittest.TestCase):
    def test_fallback_when_no_file(self):
        orig = boundaries.FILE
        boundaries.FILE = Path(tempfile.mkdtemp()) / "none.json"
        boundaries.reset()
        boundaries._tried_fetch = True                  # do not attempt a download in tests
        try:
            names = [c["name"] for c in boundaries.list_countries()]
            self.assertIn("India (approx. box)", names)
            self.assertFalse(boundaries.status()["exact"])
            r = create_app().test_client().post("/api/aoi/summary", json={"aoi": {"type": "region", "region_id": "IND"}})
            self.assertEqual(r.status_code, 200)
            self.assertFalse(r.json["no_data"])
        finally:
            boundaries.FILE = orig
            boundaries.reset()


class RdpTests(unittest.TestCase):
    def test_simplify_keeps_corners(self):
        import numpy as np
        pts = [[0, 0], [1, 0.001], [2, 0], [2, 1], [1, 1.0005], [0, 1], [0, 0]]
        out = boundaries.rdp(np.array(pts, float), 0.05)
        self.assertEqual(len(out), 5)


if __name__ == "__main__":
    unittest.main()
