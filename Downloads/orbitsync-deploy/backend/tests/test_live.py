"""Live early warning: FIRMS near-real-time -> VIIRS scale -> 7-day forecast -> API. Mock FIRMS client, no network."""
import os
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

os.environ["LIVE_ENABLED"] = "0"          # never start the background thread in tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from ml import live as mllive  # noqa: E402
from synthetic import MockClient, make_world, temp_pipeline_paths  # noqa: E402

TODAY = mllive.utc_today()
WORLD = make_world(TODAY - timedelta(days=45), TODAY, TODAY - timedelta(days=45), scale=25.0, seed=5)


class LivePlanning(unittest.TestCase):
    def test_first_refresh_covers_window_then_only_recent_days(self):
        first = mllive.plan_requests(TODAY, 35, {})
        for g, reqs in first.items():
            self.assertEqual(sum(n for _, n in reqs), 35)
            self.assertTrue(all(n <= 5 for _, n in reqs))
        fetched = {f"{g}|{(TODAY - timedelta(days=k)).isoformat()}": "x" for g in first for k in range(35)}
        again = mllive.plan_requests(TODAY, 35, fetched)
        for g, reqs in again.items():
            self.assertEqual(sum(n for _, n in reqs), mllive.REFETCH_RECENT_DAYS)    # partial days are refreshed, nothing else


class LiveForecast(unittest.TestCase):
    def test_refresh_harmonise_forecast(self):
        with temp_pipeline_paths(only_live=True):
            client = MockClient(WORLD)
            cache, state = mllive.refresh(client, today=TODAY, window=35, log=lambda *a: None)
            self.assertEqual(state["errors"], {})
            n_first = len(client.calls)
            self.assertEqual(n_first, 2 * 7)                                          # 2 sources (MODIS, SNPP) x 7 five-day requests
            live = mllive.build_live(cache, today=TODAY, window=35)
            self.assertEqual(live["as_of"], TODAY - timedelta(days=1))                 # today is partial: forecast starts from yesterday
            r = live["risk"]
            self.assertGreater(len(r["ilat"]), 5)
            self.assertTrue(np.all(r["forecast7"] >= 0))
            self.assertGreater(float(r["forecast7"].sum()), 0)
            self.assertTrue((live["n_v_day"][:-1] >= 1).all())
            # second refresh only asks for the last 3 days per source
            mllive.refresh(client, today=TODAY, window=35, log=lambda *a: None)
            self.assertEqual(len(client.calls) - n_first, 2)
            cache2, _ = mllive.load_cache()
            self.assertEqual(len(cache2["day"]), len(cache["day"]))                    # re-fetching did not double count

    def test_failed_source_is_reported_and_other_data_kept(self):
        from ml.firms_api import FirmsError
        with temp_pipeline_paths(only_live=True):
            class Flaky(MockClient):
                def area(self, source, start, days=5, bbox="world"):
                    if source == "VIIRS_SNPP_NRT":
                        raise FirmsError("HTTP 503")
                    return super().area(source, start, days, bbox)
            cache, state = mllive.refresh(Flaky(WORLD), today=TODAY, window=35, log=lambda *a: None)
            self.assertIn("VIIRS_SNPP_NRT", state["errors"])
            self.assertGreater(len(cache["day"]), 0)


class LiveApi(unittest.TestCase):
    def test_summary_contains_live_block(self):
        from app import create_app
        from services.live_service import live as service
        with temp_pipeline_paths(only_live=True):
            app = create_app(start_live=False)
            service.refresh_once(client=MockClient(WORLD))
            c = app.test_client()
            aoi = {"type": "bbox", "bbox": [-15.0, 15.0, 55.0, 75.0]}      # covers the synthetic fires (lat -10..50, lon 20..70)
            j = c.post("/api/aoi/summary", json={"aoi": aoi}).json
            lv = j["live"]
            self.assertTrue(lv["available"], lv)
            self.assertEqual(lv["status"], "ok")
            self.assertEqual(len(lv["daily"]), 35)
            self.assertTrue(lv["daily"][-1]["partial"])
            self.assertEqual(lv["forecast"]["source"], "live")
            self.assertEqual(j["outlook"]["source"], "live")                        # newer than the archive's forecast
            self.assertEqual(j["outlook_archive"]["source"], "archive")
            self.assertIn(lv["label"], ["Normal", "Rising", "High", "Surge expected"])
            self.assertGreater(lv["last_7d"], 0)
            self.assertEqual(c.get("/api/live/status").json["status"], "ok")
            risk = c.get("/api/map/risk?bbox=-15,15,55,75").json
            self.assertEqual(risk["source"], "live")
            self.assertGreater(len(risk["cells"]), 0)
            self.assertEqual(c.get("/api/map/risk?bbox=-15,15,55,75&source=archive").json["source"], "archive")
            empty = c.post("/api/aoi/summary", json={"aoi": {"type": "bbox", "bbox": [-60, -10, -50, 0]}}).json["live"]
            self.assertTrue(empty["available"])
            self.assertEqual(empty["last_7d"], 0)
            import json
            json.dumps(j, allow_nan=False)
            service.live = None
            service.status = "disabled"


if __name__ == "__main__":
    unittest.main()
