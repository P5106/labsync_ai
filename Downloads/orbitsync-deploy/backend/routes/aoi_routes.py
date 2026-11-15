from flask import Blueprint, jsonify

from routes.common import body_json, err, parse_aoi
from services import analytics_service, calendar_stats, risk_service, sensor_service
from services.live_service import live
from services.series import aoi_daily

bp = Blueprint("aoi", __name__)


@bp.post("/api/aoi/summary")
def summary():
    try:
        data = body_json()
        aoi = parse_aoi(data)
        out = calendar_stats.build_summary(aoi, data.get("start"), data.get("end"))
        out["outlook"] = risk_service.outlook_for_aoi(aoi)             # newest available forecast (live if fresher than the archive)
        out["outlook_archive"] = risk_service.outlook_for_aoi(aoi, source="archive")
        out["live"] = live.aoi_live(aoi, aoi_daily(aoi)["h_cnt"])      # FIRMS near-real-time status + 7-day forecast
        return jsonify(out)
    except ValueError as e:
        return err(str(e))


@bp.post("/api/aoi/analytics")
def analytics():
    try:
        data = body_json()
        aoi = parse_aoi(data)
        return jsonify(analytics_service.build(aoi, data.get("start"), data.get("end")))
    except ValueError as e:
        return err(str(e))


@bp.post("/api/aoi/sensors")
def sensors_breakdown():
    """Sensor-wise activity of an AOI: per-satellite totals, monthly stacks, FRP / intensity, confidence split."""
    try:
        data = body_json()
        aoi = parse_aoi(data)
        return jsonify(sensor_service.aoi_breakdown(aoi, data.get("start"), data.get("end")))
    except ValueError as e:
        return err(str(e))
