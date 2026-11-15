from flask import Blueprint, Response

from routes.common import body_json, err, parse_aoi
from services import export_service

bp = Blueprint("export", __name__)


@bp.post("/api/export/csv")
def export_csv():
    try:
        data = body_json()
        aoi = parse_aoi(data)
        csv_text = export_service.daily_csv(aoi, data.get("start"), data.get("end"))
        return Response(csv_text, mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=harmonized_burning_calendar.csv"})
    except ValueError as e:
        return err(str(e))


@bp.post("/api/export/geojson")
def export_geojson():
    try:
        data = body_json()
        aoi = parse_aoi(data)
        txt = export_service.cells_geojson(aoi, data.get("start"), data.get("end"),
                                           data.get("mode", "harmonized"), data.get("metric", "count"))
        return Response(txt, mimetype="application/geo+json",
                        headers={"Content-Disposition": "attachment; filename=harmonized_hotspot_cells.geojson"})
    except (ValueError, KeyError) as e:
        return err(str(e))
