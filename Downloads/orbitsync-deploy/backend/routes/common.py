"""Small helpers shared by route modules."""
from flask import jsonify, request

from services.aoi import AOI, AOIError


def err(msg, code=400):
    return jsonify({"error": msg}), code


def body_json():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("JSON body required")
    return data


def parse_aoi(data):
    try:
        return AOI.from_dict(data.get("aoi"))
    except AOIError as e:
        raise ValueError(str(e))
