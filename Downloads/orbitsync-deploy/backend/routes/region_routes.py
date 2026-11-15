from flask import Blueprint, jsonify

from routes.common import err
from services import boundaries

bp = Blueprint("regions", __name__)


@bp.get("/api/regions/status")
def status():
    return jsonify(boundaries.status())


@bp.get("/api/regions/countries")
def countries():
    return jsonify({"status": boundaries.status(), "countries": boundaries.list_countries()})


@bp.get("/api/regions/<region_id>/states")
def states(region_id):
    return jsonify({"states": boundaries.list_states(region_id)})


@bp.get("/api/regions/<region_id>/geometry")
def geometry(region_id):
    reg = boundaries.get_region(region_id)
    if reg is None:
        return err("unknown region", 404)
    return jsonify({"id": reg["id"], "name": reg["name"], "bbox": reg["bbox"], "fit_bbox": reg["fit_bbox"],
                    "rings": reg["rings"]})
