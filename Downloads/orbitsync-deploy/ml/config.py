"""Shared configuration for the offline ML / data pipeline.

Every script in /ml imports from here, so paths and constants live in ONE place.
"""
import os
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv():
    """Tiny .env reader (KEY=VALUE per line) so the FIRMS key never has to live in source code."""
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
RAW_DIR = ROOT / "data" / "raw"            # put the FIRMS fire_archive_*.csv files here (any sub-folder)
PROC_DIR = ROOT / "data" / "processed"     # generated artefacts (aggregates, harmonised table, metrics)
MODEL_DIR = ROOT / "ml" / "models"         # trained scikit-learn models
PARTS_DIR = PROC_DIR / "firms_parts"       # monthly per-platform cell-day aggregates downloaded by ml/s0_fetch_firms.py
LIVE_DIR = ROOT / "data" / "live"          # rolling near-real-time cache used by the live early warning

# ---- NASA FIRMS API ------------------------------------------------------------
# The key is read from the environment / .env (FIRMS_MAP_KEY=...). Never hard-code it.
FIRMS_MAP_KEY = os.environ.get("FIRMS_MAP_KEY", "").strip()
FIRMS_BASE = "https://firms.modaps.eosdis.nasa.gov"
FIRMS_MAX_DAYS = 5                         # area API: DAY_RANGE 1..5 per request
LIVE_WINDOW_DAYS = int(os.environ.get("LIVE_WINDOW_DAYS", "35"))   # >= 28 needed by the early-warning features
# Fallback first dates per platform group, used only if the data_availability endpoint cannot be read.
GROUP_START_FALLBACK = {"modis": date(2000, 11, 1), "snpp": date(2012, 1, 20)}
# Long records: train on the most recent window only (memory), then apply the models to everything.
TRAIN_WINDOW_DAYS = 1460                   # harmoniser training / validation window (~4 years)
RISK_TRAIN_DAYS = 1100                     # early-warning model training window (~3 years)

# ---- spatial / temporal grid ------------------------------------------------
CELL_DEG = 0.25                            # base grid resolution (degrees)
N_LAT = int(180 / CELL_DEG)                # 720
N_LON = int(360 / CELL_DEG)                # 1440
EPOCH = date(2025, 1, 1)                   # day index 0 (moved earlier automatically if older data is found)

# ---- platforms (index -> metadata) ------------------------------------------
# Only MODIS (Terra + Aqua) and VIIRS Suomi-NPP are used. NOAA-20 / NOAA-21 were removed on purpose: the archive holds no
# detections of them, and keeping them made the "VIIRS" unit a 3-satellite constellation of which only 1 satellite exists.
PLATFORMS = {
    0: {"name": "Terra", "family": "MODIS", "res_m": 1000},
    1: {"name": "Aqua", "family": "MODIS", "res_m": 1000},
    2: {"name": "SNPP", "family": "VIIRS", "res_m": 375},
}
PLATFORM_BY_NAME = {v["name"]: k for k, v in PLATFORMS.items()}
# Spellings seen in FIRMS downloads / API responses for the `satellite` column
PLATFORM_ALIASES = {**PLATFORM_BY_NAME, "T": 0, "Terra": 0, "A": 1, "Aqua": 1, "N": 2, "S-NPP": 2, "NPP": 2}
MODIS_IDS = [k for k, v in PLATFORMS.items() if v["family"] == "MODIS"]
VIIRS_IDS = [k for k, v in PLATFORMS.items() if v["family"] == "VIIRS"]

# ---- harmonised unit ---------------------------------------------------------
# The whole record is expressed on the VIIRS scale (VIIRS is the reference sensor, MODIS is converted to it):
#   1 harmonised unit = one Suomi-NPP VIIRS detection on a 0.25 deg cell-day  (FRP: the MW those detections add up to).
# Where SNPP observed, harmonised == the raw SNPP value (no multiplier). Where only MODIS observed, MODIS is converted to it.
NOMINAL_VIIRS = 1.0
# Minimum-activity thresholds (critical-period floor, surge minimum, "no recent activity", ...) were tuned on the old
# MODIS-equivalent unit. The SNPP-scale unit is ~4.3x larger (the former 3-satellite unit was ~13x larger = 3 x 4.33; the
# measured SNPP / MODIS count ratio on days both flew is 4.7), so every absolute count threshold is multiplied by this factor.
THRESHOLD_SCALE = 13.0 / 3.0
# Latitude bands for the MODIS->VIIRS "coverage-gap" factor (see ml/coverage.py)
COVERAGE_BAND_EDGES = [-90, -60, -40, -20, 0, 20, 40, 60, 90]

# ---- quality filters ---------------------------------------------------------
MODIS_MIN_CONFIDENCE = 30                  # MODIS confidence is 0-100; <30 is "low"
VIIRS_DROP_CONFIDENCE = {"l", "L", "low"}  # VIIRS confidence classes: l / n / h
KEEP_TYPES = {0}                           # 0 = presumed vegetation fire; 1 volcano, 2 static source, 3 offshore are dropped

# ---- file names ---------------------------------------------------------------
AGG_FILE = PROC_DIR / "platform_cellday.npz"      # step 1 output
HARM_FILE = PROC_DIR / "harmonized_cellday.npz"   # step 3 output (served by the API)
METRICS_FILE = PROC_DIR / "model_metrics.json"
RISK_FILE = PROC_DIR / "risk_latest.npz"
HARM_MODEL_COUNT = MODEL_DIR / "harmonizer_count.joblib"
HARM_MODEL_FRP = MODEL_DIR / "harmonizer_frp.joblib"
RISK_MODEL = MODEL_DIR / "risk_model.joblib"
