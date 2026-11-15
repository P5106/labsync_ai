from flask import Blueprint, jsonify

from services.live_service import live

bp = Blueprint("live", __name__)


@bp.get("/api/live/status")
def status():
    return jsonify(live.snapshot())


@bp.post("/api/live/refresh")
def refresh():
    """Ask the background thread to fetch new FIRMS data now (returns immediately; poll /api/live/status)."""
    return jsonify(live.refresh_now())
