"""History download -> aggregate -> train -> convert the whole record to the VIIRS scale -> early-warning model.
Runs on synthetic FIRMS-like data through a mock client (no network, ~10 s). Run from the project root:
    python -m unittest discover -s backend/tests -v
"""
import os
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

os.environ.setdefault("LIVE_ENABLED", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from ml import config as C  # noqa: E402
from ml import firms_api as fa  # noqa: E402
from synthetic import MockClient, make_world, temp_pipeline_paths  # noqa: E402


class FirmsApiParsing(unittest.TestCase):
    def test_availability_both_layouts(self):
        a = fa.parse_availability("data_id,min_date,max_date\nMODIS_SP,2000-11-01,2026-07-31\nVIIRS_SNPP_NRT,2026-08-01,2026-11-12\n")
        self.assertEqual(a["MODIS_SP"]["min"], date(2000, 11, 1))
        self.assertEqual(a["VIIRS_SNPP_NRT"]["max"], date(2026, 11, 12))
        b = fa.parse_availability("sensor,date,sp,nrt\nMODIS_NRT,2026-06-12,false,true\nMODIS_NRT,2026-06-13,false,true\nMODIS_SP,2026-06-01,true,false\n")
        self.assertEqual(b["MODIS_NRT"], {"min": date(2026, 6, 12), "max": date(2026, 6, 13)})
        self.assertIn("MODIS_SP", b)

    def test_area_csv_errors_are_not_swallowed(self):
        self.assertTrue(fa.parse_area_csv("").empty)
        self.assertEqual(len(fa.parse_area_csv("latitude,longitude,acq_date,satellite,confidence,frp,daynight\n1,2,2026-01-01,N,n,3.0,D\n")), 1)
        with self.assertRaises(fa.FirmsError):
            fa.parse_area_csv("Invalid MAP_KEY.", "X")

    def test_key_never_leaks_into_errors(self):
        class Boom:
            def get(self, url, timeout=0):
                import requests
                raise requests.ConnectionError(f"cannot reach {url}")
        c = fa.FirmsClient(key="SECRETKEY123", session=Boom(), max_retries=2, sleep=lambda s: None)
        with self.assertRaises(fa.FirmsError) as cm:
            c.area("VIIRS_SNPP_NRT", date(2026, 1, 1), 1)
        self.assertNotIn("SECRETKEY123", str(cm.exception))

    def test_month_chunks_switch_from_sp_to_nrt(self):
        avail = {"MODIS_SP": {"min": date(2000, 11, 1), "max": date(2026, 9, 14)},
                 "MODIS_NRT": {"min": date(2026, 9, 1), "max": date(2026, 11, 12)}}
        ch = fa.chunk_month("modis", 2026, 9, avail, date(2026, 11, 12))
        self.assertEqual(sum(n for _, n, _ in ch), 30)                              # the whole month is covered
        self.assertTrue(all(n <= 5 for _, n, _ in ch))
        self.assertEqual({s for _, _, s in ch}, {"MODIS_SP", "MODIS_NRT"})
        self.assertEqual([s for d, n, s in ch if d > date(2026, 9, 14)], ["MODIS_NRT"] * len([1 for d, n, s in ch if d > date(2026, 9, 14)]))
        feb = fa.chunk_month("modis", 2024, 2, {"MODIS_SP": {"min": date(2000, 11, 1), "max": date(2026, 1, 1)}}, date(2026, 1, 1))
        self.assertEqual(sum(n for _, n, _ in feb), 29)                             # leap year


class HistoryToViirs(unittest.TestCase):
    def test_full_chain_converts_modis_only_period(self):
        start, end, v0 = date(2018, 1, 1), date(2019, 2, 28), date(2018, 7, 1)
        world = make_world(start, end, v0)
        avail = {"MODIS_SP": {"min": start, "max": end}, "VIIRS_SNPP_SP": {"min": v0, "max": end}}
        with temp_pipeline_paths():
            from ml import s0_fetch_firms as s0, s1_aggregate as s1, s2_train_harmonizer as s2, s3_build_harmonized as s3, s4_train_risk as s4
            client = MockClient(world, avail)
            plan = s0.build_plan(list(fa.GROUPS), start, v0, end, avail)
            for g, y, m in plan:
                agg, meta = s0.fetch_month(client, g, y, m, avail, end)
                self.assertTrue(meta["complete"])
                if agg is not None:
                    s1.save_part(s0.part_path(g, y, m), agg, meta)
            n_calls = len(client.calls)
            self.assertEqual(s0.build_plan(list(fa.GROUPS), start, v0, end, avail), [])       # resumable: nothing left to fetch
            s1.main()
            s2.main()
            s3.main()
            s4.main()
            h = np.load(C.HARM_FILE)
            epoch = date.fromisoformat(str(h["epoch"]))
            self.assertEqual(epoch, start)
            n_m, n_v = h["n_m_day"], h["n_v_day"]
            conv = (n_v == 0) & (n_m > 0)
            self.assertEqual(int(conv.sum()), (v0 - start).days)                          # MODIS-only days = before VIIRS existed
            day, hc = h["day"].astype(int), h["h_cnt"]
            pre = hc[conv[day]].sum() / conv.sum()
            post = hc[~conv[day]].sum() / (~conv).sum()
            self.assertGreater(h["m_cnt"][conv[day]].sum(), 0)
            self.assertTrue(0.5 < pre / post < 2.0, (pre, post))   # converted MODIS lands on the same scale as real VIIRS
            self.assertGreater(pre, 3 * h["m_cnt"][conv[day]].sum() / conv.sum())             # ... far above raw MODIS
            self.assertTrue(C.RISK_FILE.exists() and C.HARM_MODEL_COUNT.exists())
            self.assertGreater(n_calls, 100)

    def test_api_parts_win_over_csv_for_same_platform_day(self):
        from ml import s1_aggregate as s1
        import pandas as pd
        day = date(2020, 1, 1)
        df = pd.DataFrame({"latitude": [10.1], "longitude": [20.1], "acq_date": [day.isoformat()], "satellite": ["N"],
                           "confidence": ["n"], "frp": [5.0], "daynight": ["D"]})
        agg, _ = s1.reduce_chunk(df, s1.EPOCH_1970, 2)       # no `type` column (API data) must work
        self.assertEqual(int(agg["cnt"].sum()), 1)
        low = df.assign(confidence="l")
        self.assertIsNone(s1.reduce_chunk(low, s1.EPOCH_1970, 2)[0])       # low-confidence VIIRS dropped


if __name__ == "__main__":
    unittest.main()
