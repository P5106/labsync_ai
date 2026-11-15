# Deploying OrbitSync (Flask API + React UI in one container)

## 1. Docker (any VM, Fly.io, Render, Railway, Cloud Run, ...)
```bash
cp .env.example .env          # then paste your FIRMS_MAP_KEY into .env
docker compose up --build -d  # http://localhost:8000
```
Plain Docker: `docker build -t orbitsync . && docker run -p 8000:8000 -e FIRMS_MAP_KEY=... -v orbitsync-live:/app/data/live orbitsync`

* On a hosting platform, set `FIRMS_MAP_KEY` as a **secret/environment variable**, attach a small persistent volume at
  `/app/data/live`, and use `/api/health` as the health check. `PORT` is honoured.
* Keep **one instance / one worker**: the live refresh runs as a background thread inside the app.
* Without a key the app still works on the archive; the badge shows `LIVE OFF`.

## 2. Without Docker
```bash
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
cp .env.example .env
gunicorn --chdir backend -w 1 --threads 8 --timeout 120 -b 0.0.0.0:8000 wsgi:app
```
(`python backend/app.py` also works for a quick local run.)

## How live data behaves
* The backend refreshes FIRMS every `LIVE_REFRESH_MINUTES` (default 180). On restart/redeploy a cache younger than that is
  reused, so nothing is downloaded again straight away.
* The browser polls `/api/live/status` once a minute (every 10 s only while the server is fetching), pauses while the
  tab is hidden, and stops completely if live is switched off. New data replaces the numbers quietly, with no loading screen.
* The refresh button in the header fetches immediately.

## Dates
Sidebar -> Date Range: type the From/To dates, use the calendar, or press a preset. Dates outside the loaded record are
clamped (with a note); From after To moves the other date.

## Notes
* `scikit-learn` is pinned to 1.7.1 because the shipped `ml/models/*.joblib` were trained with it.
* The real `.env` (it held a FIRMS key) is intentionally **not** in this package. Create your own; consider rotating the old key.
* `data/processed/firms_parts` (raw monthly downloads) is only needed to re-run the ML pipeline; it is excluded from the image.
