from flask import Blueprint, Response

from routes.common import body_json, err, parse_aoi
from services import report_service

bp = Blueprint("report", __name__)


@bp.post("/api/report/regional")
def regional_report():
    """Self-contained HTML report (open it, then print to PDF if needed): statistics, sensor comparison, critical periods, map."""
    try:
        data = body_json()
        aoi = parse_aoi(data)
        html = report_service.build_html(aoi, data.get("start"), data.get("end"))
        return Response(html, mimetype="text/html",
                        headers={"Content-Disposition": "attachment; filename=regional_fire_report.html"})
    except ValueError as e:
        return err(str(e))
