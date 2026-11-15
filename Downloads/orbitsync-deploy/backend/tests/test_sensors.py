"""Per-satellite filters, confidence, cell detail, sensor breakdown, disagreement, report (real processed data)."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LIVE_ENABLED", "0")
from app import create_app  # noqa: E402

AOI = {"type": "bbox", "bbox": [-15.0, -70.0, 2.0, -50.0]}


class SensorApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = create_app(start_live=False).test_client()
        m = cls.c.get("/api/meta").json
        cls.meta = m
        cls.avail = {s["key"]: s for s in m["sensors"]}
        e = m["record"]["end"]
        cls.q = f"bbox=-15,-70,2,-50&start={m['record']['start']}&end={e}&zoom=5"

    def cells(self, **kw):
        extra = "".join(f"&{k}={v}" for k, v in kw.items())
        r = self.c.get(f"/api/map/cells?{self.q}{extra}")
        self.assertEqual(r.status_code, 200, r.json)
        return r.json

    def test_meta_lists_three_satellites_with_availability(self):
        self.assertEqual([s["key"] for s in self.meta["sensors"]], ["terra", "aqua", "snpp"])
        self.assertTrue(self.avail["terra"]["available"])
        self.assertEqual(self.avail["terra"]["res_m"], 1000)
        self.assertEqual(self.avail["snpp"]["res_m"], 375)
        self.assertIn("MODIS", self.meta["confidence_definitions"])

    def test_satellites_add_up_to_their_family(self):
        t = lambda s, **k: self.cells(sensor=s, **k)["total"]       # noqa: E731
        self.assertAlmostEqual(t("terra") + t("aqua"), t("modis"), delta=1)
        self.assertAlmostEqual(t("snpp"), t("viirs"), delta=1)                # VIIRS family == Suomi NPP only

    def test_confidence_classes_partition_the_total(self):
        for s in ("terra", "snpp", "modis", "viirs"):
            allc = self.cells(sensor=s)["total"]
            hi = self.cells(sensor=s, confidence="high")["total"]
            nom = self.cells(sensor=s, confidence="nominal")["total"]
            self.assertAlmostEqual(hi + nom, allc, delta=1, msg=s)
            self.assertGreater(hi, 0)

    def test_low_confidence_is_reported_as_not_recorded(self):
        j = self.cells(sensor="snpp", confidence="low")
        if not self.meta["per_satellite_data"]["low_confidence_recorded"]:
            self.assertEqual(j["cells"], [])
            self.assertTrue(any("not recorded" in n for n in j["notes"]))

    def test_harmonized_ignores_confidence_with_a_note(self):
        a, b = self.cells(sensor="harmonized"), self.cells(sensor="harmonized", confidence="high")
        self.assertEqual(a["total"], b["total"])
        self.assertTrue(b["notes"])

    def test_frp_with_confidence_filter_notes_the_limitation(self):
        j = self.cells(sensor="snpp", metric="frp", confidence="high")
        self.assertTrue(any("per confidence class" in n for n in j["notes"]))

    def test_removed_satellites_are_rejected(self):
        for s in ("n20", "n21"):                                             # NOAA-20 / NOAA-21 are no longer part of the app
            self.assertEqual(self.c.get(f"/api/map/cells?{self.q}&sensor={s}").status_code, 400)
            self.assertNotIn(s, self.avail)

    def test_bad_arguments(self):
        self.assertEqual(self.c.get(f"/api/map/cells?{self.q}&sensor=bogus").status_code, 400)
        self.assertEqual(self.c.get(f"/api/map/cells?{self.q}&sensor=terra&confidence=zzz").status_code, 400)

    def test_old_mode_parameter_still_works(self):
        self.assertGreater(self.cells(mode="viirs")["total"], 0)

    def test_cell_detail_has_metadata(self):
        c0 = self.cells(sensor="aqua")["cells"][0]
        r = self.c.get(f"/api/map/cell-detail?south={c0[0]}&west={c0[1]}&size={self.cells(sensor='aqua')['cell_deg']}"
                       f"&start={self.meta['record']['start']}&end={self.meta['record']['end']}&sensor=aqua")
        self.assertEqual(r.status_code, 200)
        j = r.json
        self.assertEqual(len(j["platforms"]), 3)
        aqua = next(p for p in j["platforms"] if p["key"] == "aqua")
        self.assertEqual(aqua["res_m"], 1000)
        self.assertGreater(aqua["detections"], 0)
        self.assertEqual(aqua["high_conf"] + aqua["nominal_conf"], aqua["detections"])
        self.assertGreater(len(j["records"]), 0)
        rec = j["records"][0]
        for k in ("date", "satellite", "lat", "lon", "frp_total_mw", "frp_max_mw", "high_conf", "nominal_conf", "res_m"):
            self.assertIn(k, rec)
        self.assertEqual(rec["satellite"], "Aqua")
        self.assertIn("harmonized", j)

    def test_sensor_breakdown(self):
        r = self.c.post("/api/aoi/sensors", json={"aoi": AOI})
        self.assertEqual(r.status_code, 200)
        j = r.json
        self.assertEqual(len(j["platforms"]), 3)
        shares = sum(p["share_pct"] for p in j["platforms"])
        self.assertAlmostEqual(shares, 100, delta=0.5)
        self.assertGreater(len(j["monthly"]), 0)
        self.assertEqual(set(j["monthly"][0]["counts"]), {"terra", "aqua", "snpp"})
        self.assertEqual(j["confidence"]["MODIS"]["high"] + j["confidence"]["MODIS"]["nominal"], j["confidence"]["MODIS"]["detections"])

    def test_disagreement_layer(self):
        j = self.c.get(f"/api/map/disagreement?{self.q}").json
        self.assertIn("index", j["fields"])
        for c in j["cells"]:
            self.assertTrue(-1.0 <= c[2] <= 1.0)

    def test_processing_report(self):
        j = self.c.get("/api/meta/processing").json
        self.assertTrue(j["available"])
        self.assertIn("duplicate_rule", j)
        t = j["totals"]
        self.assertEqual(t["rows_downloaded"] - t["rows_kept"], t["removed_in_total"])

    def test_regional_report_is_self_contained_html(self):
        r = self.c.post("/api/report/regional", json={"aoi": {**AOI, "name": "<b>x</b>"}})
        self.assertEqual(r.status_code, 200)
        html = r.data.decode()
        self.assertIn("<svg", html)
        self.assertIn("Sensor comparison", html)
        self.assertNotIn("<b>x</b>", html)                 # the area name is HTML-escaped
        self.assertNotIn("http://", html.replace("http://www.w3.org", ""))

    def test_analytics_validation_series(self):
        j = self.c.post("/api/aoi/analytics", json={"aoi": AOI}).json
        v = [w for w in j["weekly"] if w["validation_week"]]
        self.assertGreater(len(v), 3)
        self.assertIn("aoi_prediction_metrics", j)
        for w in v[:3]:
            self.assertAlmostEqual(w["error"], w["predicted_ref"] - w["actual_viirs_ref"], delta=0.2)


if __name__ == "__main__":
    unittest.main()
