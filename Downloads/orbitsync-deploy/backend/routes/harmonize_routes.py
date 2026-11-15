from flask import Blueprint, jsonify

from routes.common import body_json, err
from services import harmonizer_service

bp = Blueprint("harmonize", __name__)


@bp.post("/api/harmonize/predict")
def predict():
    try:
        return jsonify(harmonizer_service.predict(body_json()))
    except (ValueError, TypeError) as e:
        return err(str(e))
