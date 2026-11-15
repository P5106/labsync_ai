"""Unit tests for pure logic (no data files needed)."""
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services import calendar_stats as cs  # noqa: E402
from services.aoi import AOI, AOIError, point_in_polygon  # noqa: E402


class LogicTests(unittest.TestCase):
    def test_runs_merge_and_min_length(self):
        flag = np.array([0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0], dtype=bool)
        self.assertEqual(cs._runs(flag, 5, 1), [(1, 6)])       # gap of one day merged, length 6 kept
        self.assertEqual(cs._runs(flag, 2, 0), [(1, 3), (5, 6), (12, 13)])
        self.assertEqual(cs._runs(np.zeros(5, dtype=bool), 1, 1), [])

    def test_point_in_polygon(self):
        poly = [(0, 0), (0, 10), (10, 10), (10, 0)]
        inside = point_in_polygon([5, 15, -1], [5, 5, 5], poly)
        self.assertEqual(list(inside), [True, False, False])

    def test_aoi_validation(self):
        with self.assertRaises(AOIError):
            AOI.from_dict({"type": "bbox", "bbox": [0, 0, 0, 0]})
        a = AOI.from_dict({"type": "bbox", "bbox": [0, 0, 1, 1]})
        self.assertAlmostEqual(a.area_km2(), 12364, delta=100)  # 1x1 degree at the equator ~ 12,360 km2

    def test_seasonal_baseline_uses_other_years(self):
        dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(365 * 3)]
        doy = np.array([d.timetuple().tm_yday for d in dates])
        tm7 = 10 + 8 * np.sin(2 * np.pi * doy / 365.0)
        tm7[365 + 200] += 60                                   # one unusual spike in year 2
        base, scale, kind = cs.compute_baseline(tm7, dates)
        self.assertIn("seasonal", kind)
        self.assertLess(abs(base[365 + 200] - tm7[365 + 200] + 60), 1.0)   # baseline ignores the spike
        z = (tm7 - base) / np.maximum(scale, 1)
        self.assertGreater(z[365 + 200], 5)

    def test_single_season_falls_back_to_rolling(self):
        dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(274)]
        _, _, kind = cs.compute_baseline(np.ones(274), dates)
        self.assertIn("rolling", kind)

    def test_coverage_gap_factor(self):
        from ml.coverage import coverage_factor, coverage_gap
        lat = np.full(10000, 10.0)
        y = np.concatenate([np.full(5000, 4.0), np.full(5000, 2.0)])           # VIIRS total 30000
        has_m = np.concatenate([np.ones(5000, bool), np.zeros(5000, bool)])    # 20000 of it where MODIS saw fire
        cov = coverage_gap(lat, y, has_m)
        self.assertAlmostEqual(coverage_factor([10.0], cov)[0], 1.5, places=3)
        self.assertAlmostEqual(cov["global"], 1.5, places=3)
        self.assertTrue(all(f >= 1.0 for f in cov["factors"]))              # bands without data fall back to the global factor

    def test_modis_features_match_names(self):
        from ml.features import FEATURE_NAMES, make_features
        X = make_features([2.0, 0.0], [40.0, 0.0], [2, 2], [-8.0, 30.0])
        self.assertEqual(X.shape, (2, len(FEATURE_NAMES)))
        self.assertAlmostEqual(float(X[0, 2]), 20.0, places=4)               # mean FRP per MODIS hotspot
        self.assertEqual(float(X[1, 2]), 0.0)

    def test_f_handles_nan(self):
        self.assertIsNone(cs._f(float("nan")))
        self.assertIsNone(cs._f(np.float32("inf")))
        self.assertEqual(cs._f(1.2345, 1), 1.2)


if __name__ == "__main__":
    unittest.main()
