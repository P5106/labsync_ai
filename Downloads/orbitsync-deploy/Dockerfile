# ---- stage 1: build the React UI (so the bundle always matches the source) ----
FROM node:20-alpine AS ui
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/public public
COPY frontend/src src
ENV CI=false
RUN npm run build

# ---- stage 2: Flask API + built UI in one container ----
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend backend
COPY ml ml
COPY data data
COPY --from=ui /app/frontend/build frontend/build

# the live FIRMS cache lives here; mount a volume so a restart does not re-download it
VOLUME /app/data/live
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/api/health', timeout=4)"

# one worker on purpose (the live refresh thread runs inside it), several threads for requests
CMD ["sh", "-c", "exec gunicorn --chdir backend -w 1 --threads 8 --timeout 120 -b 0.0.0.0:${PORT} wsgi:app"]
