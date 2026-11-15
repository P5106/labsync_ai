"""Flask entry point.   Run from the project root:   python backend/app.py

* serves the JSON API under /api/*
* serves the built React app (frontend/build) at / when it exists, so one process is enough in production
* in development run `npm start` in /frontend (CRA proxies /api to port 8000)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, jsonify, send_from_directory  # noqa: E402

import config as cfg  # noqa: E402
from routes import aoi_routes, export_routes, harmonize_routes, live_routes, map_routes, meta_routes, region_routes, report_routes  # noqa: E402
from services import boundaries  # noqa: E402
from services.data_store import store  # noqa: E402
from services.live_service import live  # noqa: E402
from services.sensor_store import sensors  # noqa: E402


def create_app(start_live=True):
    app = Flask(__name__, static_folder=None)
    store.load()
    sensors.load()             # per-satellite table (optional: harmonized views work without it)
    boundaries.load()          # downloads Natural Earth borders on first run if online; else approximate boxes
    if start_live:
        live.start()           # background FIRMS near-real-time refresh (needs FIRMS_MAP_KEY; no-op otherwise)
    for mod in (meta_routes, aoi_routes, map_routes, harmonize_routes, export_routes, region_routes, live_routes, report_routes):
        app.register_blueprint(mod.bp)

    @app.after_request
    def cors(resp):                       # allows the dev server on :3000 to call :8000 directly if no proxy is used
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    @app.errorhandler(404)
    def nf(e):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(500)
    def boom(e):
        return jsonify({"error": "internal server error - see the backend console"}), 500

    @app.get("/", defaults={"path": ""})
    @app.get("/<path:path>")
    def spa(path):
        if cfg.FRONTEND_BUILD.exists():
            f = cfg.FRONTEND_BUILD / path
            if path and f.exists() and f.is_file():
                return send_from_directory(cfg.FRONTEND_BUILD, path)
            return send_from_directory(cfg.FRONTEND_BUILD, "index.html")
        return jsonify({"message": "API is running. Start the UI with `npm start` in /frontend (or run `npm run build`)."})

    return app


if __name__ == "__main__":
    create_app().run(host=cfg.HOST, port=cfg.PORT, debug=False, threaded=True)
