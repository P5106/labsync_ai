# API reference (all JSON; AOI = `{"type":"bbox","bbox":[south,west,north,east]}`, `{"type":"polygon","coordinates":[[lat,lon],...]}` or `{"type":"region","region_id":"IND"}` / `"IND:IN-PB"`)
| Method | Path | Purpose |
|---|---|---|
| GET | /api/health | liveness |
| GET | /api/meta | record extent, preset regions, model metrics |
| POST | /api/aoi/summary `{aoi,start,end}` | calendar, monthly roll-up, critical periods, anomalies, early-warning status, ML outlook |
| POST | /api/aoi/analytics `{aoi,start,end}` | weekly raw MODIS / VIIRS / MODIS-converted, agreement with VIIRS (reference), VIIRS:MODIS ratio, model validation |
| GET | /api/map/cells?bbox=s,w,n,e&start&end&mode=harmonized\|modis\|viirs&metric=count\|frp&zoom | gridded cells for the map |
| GET | /api/map/risk?bbox=&source=auto\|live\|archive | 7-day forecast cells (1 deg) |
| GET | /api/regions/countries | selectable countries + boundary status |
| GET | /api/regions/{id}/states, /api/regions/{id}/geometry | states of a country; outline rings of a region |
| POST | /api/harmonize/predict `{modis_count, modis_frp, modis_platforms?, lat?}` | MODIS stats -> VIIRS-equivalent count/FRP, coverage factor, baselines (Harmonization Lab) |
| GET | /api/live/status | live (FIRMS NRT) state: status, as_of, fetched_at, age_minutes, window, errors |
| POST | /api/live/refresh | ask the background thread to fetch now; returns status |
| POST | /api/export/csv, /api/export/geojson | downloads |
Errors: HTTP 400 `{"error": "..."}` for invalid AOI / dates / parameters.

`/api/aoi/summary` also returns `live` (daily last 35 d, last_7d, week_over_week_pct, forecast, level, label, headline, reasons, vs_archive), `outlook` (newest forecast, `source` live|archive) and `outlook_archive`.
