"""Duplicate handling + schema-2 ingest fields (synthetic rows, no data files needed)."""
import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml import config as C  # noqa: E402
from ml.dedupe import drop_exact_duplicates  # noqa: E402
from ml.s1_aggregate import add_stats, merge, new_stats, reduce_chunk  # noqa: E402


def rows(*recs):
    cols = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight"]
    return pd.DataFrame(recs, columns=cols)


class DedupeRule(unittest.TestCase):
    def test_exact_duplicate_is_removed_and_counted(self):
        df = rows((10.0, 20.0, "2025-01-05", "0215", "N", "n", 5.0, "N"),
                  (10.0, 20.0, "2025-01-05", "0215", "N", "n", 5.0, "N"),
                  (10.0, 20.0, "2025-01-05", "0215", "N", "n", 5.0, "N"))
        out, plat, st = drop_exact_duplicates(df, np.full(3, 2))
        self.assertEqual(len(out), 1)
        self.assertEqual(st["removed"], 2)
        self.assertEqual(st["by_platform"], {2: 2})

    def test_nearby_hotspots_are_never_merged(self):
        # ~400 m apart, same overpass: two genuine fires / pixels
        df = rows((10.00000, 20.0, "2025-01-05", "0215", "N", "n", 5.0, "N"),
                  (10.00400, 20.0, "2025-01-05", "0215", "N", "n", 7.0, "N"),
                  (10.00000, 20.0036, "2025-01-05", "0215", "N", "n", 9.0, "N"))
        out, _, st = drop_exact_duplicates(df, np.full(3, 2))
        self.assertEqual(len(out), 3)
        self.assertEqual(st["removed"], 0)

    def test_other_satellite_time_or_date_is_not_a_duplicate(self):
        df = rows((10.0, 20.0, "2025-01-05", "0215", "N", "n", 5.0, "N"),
                  (10.0, 20.0, "2025-01-05", "0215", "N", "n", 5.0, "N"),   # other satellite (set below)
                  (10.0, 20.0, "2025-01-05", "0305", "N", "n", 5.0, "N"),   # later overpass
                  (10.0, 20.0, "2025-01-06", "0215", "N", "n", 5.0, "N"))   # next day
        out, _, st = drop_exact_duplicates(df, np.array([2, 3, 2, 2]))
        self.assertEqual(len(out), 4)
        self.assertEqual(st["removed"], 0)

    def test_keeps_the_highest_confidence_row(self):
        df = rows((1.0, 2.0, "2025-01-05", "0100", "Terra", "40", 5.0, "D"),
                  (1.0, 2.0, "2025-01-05", "0100", "Terra", "90", 5.0, "D"),
                  (1.0, 2.0, "2025-01-05", "0100", "Terra", "60", 5.0, "D"))
        out, _, st = drop_exact_duplicates(df, np.zeros(3, dtype=int))
        self.assertEqual(len(out), 1)
        self.assertEqual(out["confidence"].iloc[0], "90")
        self.assertEqual(st["removed"], 2)

    def test_skipped_without_acquisition_time(self):
        df = rows((1.0, 2.0, "2025-01-05", "0100", "Terra", "90", 5.0, "D")).drop(columns=["acq_time"])
        df = pd.concat([df, df])
        out, _, st = drop_exact_duplicates(df, np.zeros(2, dtype=int))
        self.assertEqual(len(out), 2)
        self.assertFalse(st["applied"])


class IngestFields(unittest.TestCase):
    EPOCH = date(2025, 1, 1)

    def frame(self):
        return rows(
            (10.1, 20.1, "2025-01-05", "0215", "Terra", "85", 10.0, "N"),     # MODIS high
            (10.1, 20.1, "2025-01-05", "0215", "Terra", "85", 10.0, "N"),     # exact duplicate of the line above
            (10.1, 20.1, "2025-01-05", "1330", "Terra", "50", 20.0, "D"),     # MODIS nominal, later time
            (10.2, 20.2, "2025-01-05", "1330", "Terra", "10", 30.0, "D"),     # MODIS low (other pixel) -> not in cnt, counted in low_cnt
            (-5.2, 40.1, "2025-01-05", "0900", "N", "l", 4.0, "D"),           # VIIRS low only -> cell-day dropped
            (-5.2, 41.1, "2025-01-05", "0900", "N", "h", 6.0, "D"))           # VIIRS high

    def test_counts_classes_and_times(self):
        agg, st = reduce_chunk(self.frame(), self.EPOCH)
        self.assertEqual(st["duplicates_removed"], 1)
        self.assertEqual(st["low_confidence"], 2)
        self.assertEqual(st["kept"], 3)
        modis = agg[(agg.index // (C.N_LAT * C.N_LON) // 100000) == 0].iloc[0]
        self.assertEqual(modis["cnt"], 2)
        self.assertEqual(modis["hiconf_cnt"], 1)
        self.assertEqual(modis["low_cnt"], 1)
        self.assertAlmostEqual(modis["frp_sum"], 30.0)               # the low-confidence 30 MW is NOT added
        self.assertEqual((modis["tmin"], modis["tmax"]), (2 * 60 + 15, 13 * 60 + 30))
        self.assertEqual(len(agg), 2)                                 # MODIS cell-day + the VIIRS 'h' cell-day (low-only one is dropped)

    def test_merge_keeps_extra_fields(self):
        a, _ = reduce_chunk(self.frame(), self.EPOCH)
        m = merge([a, a])
        self.assertEqual(int(m["low_cnt"].sum()), 2 * int(a["low_cnt"].sum()))
        self.assertEqual(m["tmin"].min(), a["tmin"].min())

    def test_stats_accumulate(self):
        tot = new_stats()
        for _ in range(2):
            _, st = reduce_chunk(self.frame(), self.EPOCH)
            add_stats(tot, st)
        self.assertEqual(tot["duplicates_removed"], 2)
        self.assertEqual(tot["rows"], 12)


if __name__ == "__main__":
    unittest.main()
