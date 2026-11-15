"""Run from the project root:  python -m unittest discover -s backend/tests -v
These tests exercise every endpoint against the real processed data (run the ML pipeline first)."""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("LIVE_ENABLED", "0")
from app import create_app  # noqa: E402

AMAZON = {"type": "bbox", "bbox": [-15.0, -70.0, 2.0, -50.0]}
POLY = {"type": "polygon", "coordinates": [[-10, -60], [-10, -52], [-3, -52], [-3, -60]]}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = create_app().test_client()

    def post(self, url, body):
        return self.c.post(url, json=body)

    def test_meta(self):
        j = self.c.get("/api/meta").json
        self.assertEqual(j["record"]["start"], "2025-01-01")
        self.assertGreaterEqual(len(j["regions"]), 5)
        self.assertIn("harmonizer", j["metrics"])

    def test_summary_bbox(self):
        j = self.post("/api/aoi/summary", {"aoi": AMAZON, "start": "2025-06-01", "end": "2025-09-30"}).json
        self.assertFalse(j["no_data"])
        self.assertEqual(len(j["daily"]), 122)
        self.assertEqual(j["range"]["start"], "2025-06-01")
        self.assertTrue(any(m["label"] == "Aug" for m in j["monthly"]))
        self.assertGreater(j["stats"]["total_viirs_raw"], j["stats"]["total_modis_raw"])
        # VIIRS is the reference: where VIIRS observed (everywhere in the 2025 data) the harmonised total IS the VIIRS total,
        # and it sits far above raw MODIS
        ratio = j["stats"]["total_harmonized"] / j["stats"]["total_viirs_raw"]
        self.assertTrue(0.95 < ratio < 1.15, ratio)      # unit = SNPP detections; the few SNPP-gap days are MODIS-converted
        self.assertGreater(j["stats"]["total_harmonized"], 3 * j["stats"]["total_modis_raw"])
        self.assertGreaterEqual(len(j["critical_periods"]), 1)
        self.assertIn(j["early_warning"]["level"], (0, 1, 2, 3))
        json.dumps(j, allow_nan=False)       # must be strict JSON (no NaN)

    def test_summary_polygon_is_subset_of_bbox(self):
        a = self.post("/api/aoi/summary", {"aoi": AMAZON}).json["stats"]["total_harmonized"]
        b = self.post("/api/aoi/summary", {"aoi": POLY}).json["stats"]["total_harmonized"]
        self.assertGreater(a, b)
        self.assertGreater(b, 0)

    def test_empty_area(self):
        j = self.post("/api/aoi/summary", {"aoi": {"type": "bbox", "bbox": [-60, -10, -50, 0]}}).json   # open South Atlantic
        self.assertTrue(j["no_data"])

    def test_validation_errors(self):
        self.assertEqual(self.post("/api/aoi/summary", {"aoi": {"type": "bbox", "bbox": [10, 0, 5, 20]}}).status_code, 400)
        self.assertEqual(self.post("/api/aoi/summary", {"aoi": {"type": "polygon", "coordinates": [[0, 0]]}}).status_code, 400)
        self.assertEqual(self.post("/api/aoi/summary", {"aoi": AMAZON, "start": "2025-09-01", "end": "2025-06-01"}).status_code, 400)
        self.assertEqual(self.post("/api/aoi/summary", {"aoi": AMAZON, "start": "not-a-date"}).status_code, 400)
        self.assertEqual(self.c.post("/api/aoi/summary", data="x").status_code, 400)

    def test_dates_clamped(self):
        j = self.post("/api/aoi/summary", {"aoi": AMAZON, "start": "2020-01-01", "end": "2030-01-01"}).json
        self.assertEqual(j["range"]["days"], 274)

    def test_analytics(self):
        j = self.post("/api/aoi/analytics", {"aoi": AMAZON}).json
        self.assertGreater(len(j["weekly"]), 20)
        ag = j["agreement_with_viirs"]
        # the MODIS -> VIIRS conversion must close the gap to VIIRS that raw MODIS has
        self.assertLess(ag["converted"]["median_abs_pct_diff"], ag["raw_modis"]["median_abs_pct_diff"])
        self.assertGreater(ag["converted"]["r"], 0.9)
        self.assertTrue(0.7 < ag["converted"]["total_ratio"] < 1.3, ag["converted"]["total_ratio"])

    def test_map_cells(self):
        j = self.c.get("/api/map/cells?bbox=-15,-70,2,-50&start=2025-08-01&end=2025-08-31&mode=harmonized&zoom=5").json
        self.assertGreater(len(j["cells"]), 10)
        self.assertEqual(len(j["cells"][0]), len(j["fields"]))
        self.assertLessEqual(len(j["cells"]), 6000)
        raw = self.c.get("/api/map/cells?bbox=-15,-70,2,-50&start=2025-08-01&end=2025-08-31&mode=viirs&zoom=5").json
        # VIIRS is the reference scale: where VIIRS observed, harmonised == raw VIIRS, and raw MODIS is far below
        self.assertAlmostEqual(raw["total"], j["total"], delta=0.01 * raw["total"])
        modis = self.c.get("/api/map/cells?bbox=-15,-70,2,-50&start=2025-08-01&end=2025-08-31&mode=modis&zoom=5").json
        self.assertLess(modis["total"], j["total"])
        g = self.c.get("/api/map/cells?zoom=2&mode=modis&metric=frp").json      # whole globe stays under the cell cap
        self.assertLessEqual(len(g["cells"]), 6000)
        self.assertEqual(self.c.get("/api/map/cells?mode=bad").status_code, 400)

    def test_risk_layer(self):
        j = self.c.get("/api/map/risk?bbox=-15,-70,2,-50").json
        self.assertTrue(j["available"])
        self.assertGreater(len(j["cells"]), 0)

    def test_predict(self):
        a = self.post("/api/harmonize/predict", {"modis_count": 8, "modis_frp": 300, "lat": -8}).json
        b = self.post("/api/harmonize/predict", {"modis_count": 1, "modis_frp": 30, "lat": -8}).json
        self.assertGreater(a["viirs_equivalent"]["count"], b["viirs_equivalent"]["count"])
        self.assertGreater(a["viirs_equivalent"]["count"], 8)       # VIIRS-equivalent is far above raw MODIS
        self.assertGreaterEqual(a["coverage_factor"]["count"], 1.0)
        self.assertEqual(self.post("/api/harmonize/predict", {"modis_count": -1, "modis_frp": 3}).status_code, 400)
        self.assertEqual(self.post("/api/harmonize/predict", {"modis_count": 0, "modis_frp": 0}).status_code, 400)
        self.assertEqual(self.post("/api/harmonize/predict", {"modis_count": 3, "modis_frp": 30, "modis_platforms": 3}).status_code, 400)

    def test_exports(self):
        r = self.post("/api/export/csv", {"aoi": AMAZON, "start": "2025-08-01", "end": "2025-08-10"})
        lines = r.data.decode().strip().splitlines()
        self.assertEqual(len(lines), 11)
        self.assertIn("attachment", r.headers["Content-Disposition"])
        g = self.post("/api/export/geojson", {"aoi": POLY, "start": "2025-08-01", "end": "2025-08-10"})
        fc = json.loads(g.data)
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertGreater(len(fc["features"]), 0)


if __name__ == "__main__":
    unittest.main()
