from flask import Blueprint, jsonify

import config as cfg
import json

from services.data_store import store
from services.sensor_store import CONFIDENCE_DEFINITIONS, sensors
from services.live_service import live

bp = Blueprint("meta", __name__)


@bp.get("/api/health")
def health():
    return jsonify({"status": "ok", "loaded": store.loaded})


@bp.get("/api/meta")
def meta():
    return jsonify({
        "record": {"start": str(store.start_date), "end": str(store.end_date), "days": store.n_days},
        "cell_deg": cfg.CELL_DEG, "table_rows": int(len(store.day)),
        "regions": cfg.REGIONS,
        "modes": [
            {"id": "harmonized", "label": "Unified Harmonized (ML, VIIRS-equivalent)"},
            {"id": "modis", "label": "Raw MODIS only (~1 km)"},
            {"id": "viirs", "label": "Raw VIIRS only (~375 m)"},
        ],
        "metrics": store.metrics,
        "sensors": sensors.availability(),
        "confidence_definitions": CONFIDENCE_DEFINITIONS,
        "per_satellite_data": {"available": sensors.loaded, "error": sensors.error,
                               "low_confidence_recorded": bool(sensors.loaded and sensors.has_low),
                               "acquisition_time_recorded": bool(sensors.loaded and sensors.has_time)},
        "risk_available": store.risk is not None,
        "live": live.snapshot(),
    })


@bp.get("/api/meta/processing")
def processing():
    """Data-processing summary: what was downloaded, removed (duplicates / quality filter) and kept - per source and satellite."""
    f = cfg.ML.PROC_DIR / "processing_report.json"
    if not f.exists():
        return jsonify({"available": False, "message": "Run `python -m ml.processing_report` (or the pipeline) to create the report."})
    rep = json.loads(f.read_text())
    rep["available"] = True
    return jsonify(rep)
