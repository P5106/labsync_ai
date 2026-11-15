"""Backend settings. Paths come from the ML pipeline config so both sides always agree."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # lets the backend import the `ml` package (features, model wrapper)
    sys.path.insert(0, str(ROOT))

from ml import config as ML  # noqa: E402

HARM_FILE = ML.HARM_FILE
RISK_FILE = ML.RISK_FILE
METRICS_FILE = ML.METRICS_FILE
HARM_MODEL_COUNT = ML.HARM_MODEL_COUNT
HARM_MODEL_FRP = ML.HARM_MODEL_FRP
THRESHOLD_SCALE = ML.THRESHOLD_SCALE      # count thresholds were tuned on the old MODIS-equivalent unit; VIIRS scale is ~13x larger
NOMINAL_VIIRS = ML.NOMINAL_VIIRS
CELL_DEG = ML.CELL_DEG
N_LON = ML.N_LON
N_LAT = ML.N_LAT
import os  # noqa: E402

# ---- live early warning (NASA FIRMS near-real-time) ----
FIRMS_MAP_KEY = ML.FIRMS_MAP_KEY                                           # from .env / environment, never from source code
LIVE_ENABLED = os.environ.get("LIVE_ENABLED", "1") not in ("0", "false", "False", "")
LIVE_REFRESH_MINUTES = int(os.environ.get("LIVE_REFRESH_MINUTES", "180"))   # VIIRS/MODIS NRT lands ~3 h after each overpass
LIVE_WINDOW_DAYS = ML.LIVE_WINDOW_DAYS
FRONTEND_BUILD = ROOT / "frontend" / "build"
HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8000"))

MAX_MAP_CELLS = 6000        # safety cap for /api/map/cells
MAX_POLYGON_POINTS = 500

# Preset areas of interest (bbox = [south, west, north, east])
REGIONS = [
    {"id": "amazon", "name": "Amazon Basin (Brazil)", "bbox": [-15.0, -70.0, 2.0, -50.0]},
    {"id": "california", "name": "California, USA", "bbox": [32.5, -124.5, 42.0, -114.0]},
    {"id": "australia", "name": "SE Australia", "bbox": [-39.0, 140.0, -28.0, 154.0]},
    {"id": "boreal", "name": "Siberian Boreal (Yakutia)", "bbox": [55.0, 105.0, 70.0, 150.0]},
    {"id": "canada", "name": "Canadian Boreal", "bbox": [48.0, -125.0, 62.0, -90.0]},
    {"id": "congo", "name": "Central Africa Savanna", "bbox": [-15.0, 12.0, 5.0, 35.0]},
    {"id": "indus", "name": "Indo-Gangetic Plain (agri burns)", "bbox": [24.0, 71.0, 32.5, 89.0]},
    {"id": "indonesia", "name": "Sumatra & Kalimantan", "bbox": [-5.0, 95.0, 5.0, 118.0]},
    {"id": "seasia", "name": "Mainland SE Asia", "bbox": [10.0, 96.0, 24.0, 108.0]},
    {"id": "mediterranean", "name": "Mediterranean Europe", "bbox": [35.0, -10.0, 45.0, 30.0]},
]
