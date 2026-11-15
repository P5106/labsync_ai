from flask import Blueprint, jsonify, request

from routes.common import err
from services import map_service, risk_service, sensor_service
from services.aoi import AOI, AOIError
from services.data_store import store

bp = Blueprint("map", __name__)


def _bbox_arg():
    raw = request.args.get("bbox")
    if not raw:
        return [-90.0, -180.0, 90.0, 180.0]
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be south,west,north,east")
    s, w, n, e = parts
    return [max(-90, s), max(-180, w), min(90, n), min(180, e)]


@bp.get("/api/map/cells")
def cells():
    try:
        bbox = _bbox_arg()
        d0, d1 = store.clamp_range(request.args.get("start"), request.args.get("end"))
        zoom = int(float(request.args.get("zoom", 5)))
        sensor = request.args.get("sensor") or request.args.get("mode", "harmonized")      # `mode` kept for old clients
        return jsonify(map_service.cells(bbox, d0, d1, sensor, request.args.get("metric", "count"), zoom,
                                         confidence=request.args.get("confidence", "all")))
    except ValueError as e:
        return err(str(e))


@bp.get("/api/map/cell-detail")
def cell_detail():
    """Original observation metadata for one map block: per-satellite summary + individual cell-day records."""
    try:
        d0, d1 = store.clamp_range(request.args.get("start"), request.args.get("end"))
        return jsonify(sensor_service.cell_detail(
            float(request.args["south"]), float(request.args["west"]), float(request.args["size"]), d0, d1,
            request.args.get("sensor") or "harmonized"))
    except KeyError as e:
        return err(f"missing parameter {e}")
    except ValueError as e:
        return err(str(e))


@bp.get("/api/map/disagreement")
def disagreement():
    """Sensor-disagreement layer: where MODIS and VIIRS show a different spatial pattern of activity."""
    try:
        bbox = _bbox_arg()
        d0, d1 = store.clamp_range(request.args.get("start"), request.args.get("end"))
        return jsonify(sensor_service.disagreement(bbox, d0, d1, int(float(request.args.get("zoom", 5)))))
    except ValueError as e:
        return err(str(e))


@bp.get("/api/map/risk")
def risk():
    try:
        src = request.args.get("source", "auto")
        if src not in ("auto", "live", "archive"):
            raise ValueError("source must be auto|live|archive")
        return jsonify(risk_service.risk_cells(_bbox_arg(), src))
    except ValueError as e:
        return err(str(e))
