# Pyronix - Harmonization of MODIS and VIIRS Hot Spots (SNPP-scale edition)
2026 NASA Space Apps Challenge. A web application that harmonizes MODIS and VIIRS active-fire records into one
**burning-activity calendar** for any area of interest (AOI), with critical periods, unusual-condition detection and a
7-day ML early-warning outlook.

**This edition uses VIIRS Suomi NPP (SNPP) as the reference sensor.** Only MODIS (Terra + Aqua) and SNPP are used; NOAA-20 / NOAA-21 were removed. Everything is expressed in *SNPP-equivalent detections* (1 unit = one SNPP detection, `NOMINAL_VIIRS = 1`). Where SNPP observed, the harmonized value IS the raw SNPP value; where only
MODIS observed, MODIS is converted to the SNPP scale by a trained model.

## NEW: full history converted to VIIRS + live early warning (NASA FIRMS API)
The FIRMS MAP_KEY lives in `.env` (`FIRMS_MAP_KEY=...`, git-ignored; template in `.env.example`). It is never written into source files.

### 1. Old data from the beginning -> VIIRS scale
```bash
python -m ml.s0_fetch_firms --dry-run                  # print the plan (months x platforms, ~API requests)
python -m ml.s0_fetch_firms                            # MODIS 2000-11 -> yesterday, VIIRS 2012-01 -> yesterday (resumable)
python -m ml.s0_fetch_firms --viirs-from 2019-01-01    # much faster: VIIRS is only needed for the overlap/training period
python -m ml.run_pipeline --force                      # s1 merge, s2 train MODIS->VIIRS, s3 convert EVERYTHING, s4 early-warning model
python -m ml.run_pipeline --fetch                      # = s0 + the whole pipeline in one go
```
* Each API answer (<= 5 days, whole world) is quality-filtered and reduced on the fly to 0.25 deg cell-days and stored as a small monthly part in
  `data/processed/firms_parts/`. Completed months are never downloaded again; months fetched as near-real-time are replaced by standard-processing
  data once FIRMS has it. Raw CSVs in `data/raw/` still work and can be mixed in (API parts win on overlap).
* Days before VIIRS existed (before 2012-01-20) become MODIS **converted to the VIIRS scale**; from then on the harmonized value is the VIIRS value.
  The calendar shows how many days of the selected range are converted, and each daily row has `source: viirs | modis_converted`.
* Long records: the harmonizer is trained on the most recent `TRAIN_WINDOW_DAYS` (4 y), the early-warning model on `RISK_TRAIN_DAYS` (3 y),
  and the conversion runs one year at a time (`ml/config.py`). Expect a **few hours** of download and roughly 16 GB RAM for 2000 -> today; use `--viirs-from`.

### 2. Live early warning (Early Warning tab, map risk overlay, sidebar card)
With a key present, the backend starts a background thread (`backend/services/live_service.py`) that every `LIVE_REFRESH_MINUTES` (default 180) pulls the last
`LIVE_WINDOW_DAYS` (35) of near-real-time detections (MODIS, SNPP), harmonizes them with the same models as the archive and
forecasts the **next 7 days** with the early-warning model, as of the last complete UTC day. Only missing days plus the last 3 days are downloaded on a refresh;
the cache is in `data/live/`. The UI shows a LIVE badge (with a refresh button), the live level/headline, last-7-day and week-over-week numbers,
the 35-day curve, forecast vs typical week, cells to watch, and a percentile against the same season in the archive (needs a multi-year archive).
`python -m ml.live` prints the same forecast globally in the console. API: `GET /api/live/status`, `POST /api/live/refresh`, `summary.live`,
`/api/map/risk?source=auto|live|archive`. Without a key, or offline, everything falls back to the archive forecast.
Live switches: `LIVE_ENABLED=0`, `LIVE_REFRESH_MINUTES`, `LIVE_WINDOW_DAYS`.

### What was and was not verified (read this)
* Verified: 37 unit/integration tests pass (`python -m unittest discover -s backend/tests -v`), including the whole chain download -> aggregate -> train -> convert ->
  forecast on **synthetic** FIRMS-like data through a mock client, and the live path with the shipped models.
* **Not verified: real calls to FIRMS.** The build sandbox had no internet. The URL formats, the 5-day limit, the source names and the
  data_availability endpoint follow NASA's published API docs, and the response parsing is defensive, but run `python -m ml.s0_fetch_firms --dry-run` and
  `python -m ml.live` first. The full 2000 -> today run and the React changes were not run/compiled here either (`npm start` and check the Early Warning tab).
* The early-warning model's live forecast uses the 35-day window for its "activity to date" feature. Checked against the shipped 2025 data this stays within ~10 % of the
  full-history forecast (per-cell log-correlation 0.99). Forecast skill is the same modest improvement over persistence reported above.
* FIRMS NRT data carry no `type` flag, so volcanoes/industrial flares are not removed in live data (archive CSVs with `type` are still filtered). API standard-processing
  data may behave likewise.
* Live data are not in the calendar/map archive layers; bring the archive up to date with `python -m ml.run_pipeline --fetch`.
* The shipped `data/processed` still covers only 2025-01-01 -> 2025-10-01 until you run the history download.

## NEW: sensor provenance, confidence, duplicates, methodology, validation (this edition)
| Feature | Where |
|---|---|
| Individual satellite filters (Terra, Aqua, Suomi NPP, all MODIS, harmonized) | Sidebar "Sensor Filters"; `backend/services/sensor_store.py`, `sensor_service.py`; `GET /api/map/cells?sensor=` |
| Hotspot popup with satellite, resolution, date, lat/lon, FRP (total/max), confidence, day/night, UTC time range | `GET /api/map/cell-detail`; `components/map/cellPopup.js` |
| Confidence filter (All / High / Nominal / Low) with MODIS-vs-VIIRS definitions; original values kept, never merged | Sidebar; `?confidence=` |
| Exact-duplicate handling + data-processing summary | `ml/dedupe.py`, `ml/processing_report.py`, `GET /api/meta/processing`; "How Harmonization Works" tab |
| "How Harmonization Works" page (pipeline diagram, why VIIRS, why not combine, how the ML estimates, missed fires, limits) | `components/method/` |
| Sensor-wise breakdown in the Burning Calendar (stacked monthly detections / FRP / intensity, confidence split) | `POST /api/aoi/sensors`; `calendar/SensorBreakdown.jsx` |
| Actual VIIRS vs raw MODIS vs ML-predicted, error chart, scatter, plain-language metrics, "estimate not measurement" notice | Cross-Sensor Analytics; `analytics/ActualVsPredicted.jsx` |
| Early-warning reliability panel | Early Warning tab |
| Sensor-disagreement map layer, intensity metric (MW/detection), downloadable regional report (HTML, print to PDF) | Sidebar layer/metric; `GET /api/map/disagreement`; `POST /api/report/regional` |

**Duplicate rule** (`ml/dedupe.py`): same satellite + acq_date + acq_time (UTC) + identical lat/lon (5 dp) = one observation, highest confidence kept.
Nearby hotspots, other satellites and later overpasses are never removed. Without `acq_time` the rule is skipped.

**What the shipped archive can and cannot show (read this)**
* It was aggregated to 0.25 deg cell-days **before** these features existed, so it has no exact acquisition time, no low-confidence counts and no duplicate counts. The UI says "not recorded" instead of inventing values; popups show the day/night split.
* NOAA-20 and NOAA-21 were removed from the project (config, API, UI, live feed). Only Terra, Aqua and Suomi NPP exist.
* The SNPP archive has missing 5-day download blocks (e.g. 2025-03-21..25, 2025-08-11..15). On those days the harmonized value is MODIS-converted. Re-run `python -m ml.s0_fetch_firms --groups snpp` to fill them.
* To record duplicates, low-confidence counts and acquisition-time ranges: `python -m ml.s0_fetch_firms --upgrade-schema` then `python -m ml.run_pipeline --force`. Older parts keep working.
* FRP is stored per cell-day, so it cannot be split by confidence class; the FRP views ignore the confidence filter and say so.
* The confidence filter applies to raw sensor views; the harmonized layer is ML-converted and is shown unfiltered.
* **Fixed:** Cross-Sensor Analytics compared the 3-satellite "converted" series with raw single-satellite VIIRS, which showed an artificial +300 % error when fewer than 3 VIIRS satellites are loaded. It now compares on the SNPP scale (no multiplier) on weeks fully observed by SNPP.
* Tests: `python -m unittest backend.tests.test_duplicates backend.tests.test_sensors` (23 tests) and `cd frontend && npm test` (7 render tests on real API fixtures). Seven older tests in `test_api.py` / `test_live.py` already failed before this edition (they hard-code the old 2025-only data; the pickled models also need the scikit-learn version they were trained with).

## What is in the box
| Challenge requirement | Where it is implemented |
|---|---|
| Records split across sensors that cannot be compared directly | `ml/` - ML harmonizer maps MODIS (1 km) statistics to **VIIRS-equivalent** detections / FRP, plus a coverage-gap factor for small fires MODIS cannot see; validated on held-out days against two classic baselines |
| Burning-activity calendar from hotspots | **Burning Calendar** tab: daily series, day-by-day heatmap calendar, monthly roll-up |
| Select an area of interest | **any country and its states/provinces** (searchable, e.g. India -> Punjab), 10 biome presets, or **draw a rectangle / polygon** on the map; every shape is analysed server-side |
| Examine historical fire patterns | map time window, date range, raw MODIS / raw VIIRS / harmonized modes, per-cell popups |
| Unusual conditions | robust z-score vs. seasonal baseline (other years when available, else rolling 91-day median) |
| Critical periods | runs where the 7-day mean reaches the area's own 90th percentile (gaps <= 3 d merged, >= 5 d long) |
| Early warning for responders | **Early Warning** tab + sidebar card: current phase, threshold exceedance, week-over-week, FRP anomaly, ML 7-day forecast, "cells to watch" |
| Compare sensors | **Cross-Sensor Analytics** tab: weekly raw MODIS vs VIIRS vs MODIS-converted, VIIRS:MODIS ratio, model validation tables |
| Export | CSV (calendar) and GeoJSON (cells) from the map tab |

## Project layout (every part is its own file)
```
ml/                       offline pipeline (Python)
  firms_api.py            FIRMS API client (area + availability, retries, key scrubbing)
  s0_fetch_firms.py       NEW  download the full record into monthly parts
  live.py                 NEW  near-real-time ingestion + 7-day forecast core
  harmonize_core.py       NEW  MODIS->VIIRS conversion shared by s3 and live
  config.py               paths, grid, quality filters, harmonised unit (NOMINAL_VIIRS), THRESHOLD_SCALE  <- change settings here
  s1_aggregate.py         stream raw CSVs -> platform x day x 0.25 deg cell
  features.py             MODIS-side feature engineering (shared by training AND the live API)
  coverage.py             coverage-gap factor: VIIRS activity in cells where MODIS saw nothing
  model_defs.py           CalibratedLogModel (gradient boosting + mean calibration)
  s2_train_harmonizer.py  train MODIS->VIIRS + temporal validation + baselines + feature importance
  s3_build_harmonized.py  apply model -> data/processed/harmonized_cellday.npz
  s4_train_risk.py        7-day early-warning model + latest outlook
  run_pipeline.py         runs s1..s4
backend/                  Flask API
  app.py                  entry point (also serves the built frontend)
  config.py               settings, preset regions
  services/               data_store, aoi, boundaries (countries/states), series, calendar_stats, risk_service,
                          harmonizer_service, map_service, analytics_service, export_service
  routes/                 one blueprint per concern (meta, aoi, map, harmonize, export, regions)
  tests/                  27 tests: python -m unittest discover -s backend/tests -v
frontend/                 React app (same Pyronix dark UI as the prototype)
  src/App.jsx             state + layout only
  src/components/{layout,sidebar,map,calendar,warning,analytics,lab,common}
  src/services/api.js     every HTTP call
  src/hooks, src/utils, src/constants
scripts/fetch_boundaries.py   downloads Natural Earth country + state borders (also done automatically on first backend start)
data/boundaries/          regions.json written by the download (countries + states)
data/raw/                 put the FIRMS fire_archive_*.csv files here
data/processed/           generated artefacts (shipped pre-built, so the app runs immediately)
```

## Run it
```bash
# 1) backend (Python 3.10+)
pip install -r requirements.txt
python backend/app.py                       # http://localhost:8000  (API)

# 2) frontend (Node 18+), second terminal
cd frontend && npm install && npm start     # http://localhost:3000  (proxies /api -> :8000)

# or one process: npm run build, then python backend/app.py serves frontend/build at :8000
```
The pre-computed data/models in `data/processed` and `ml/models` are included, so steps 1-2 work out of the box.

## Countries and states
On the first start the backend downloads Natural Earth borders (needs internet, ~1 min, one time) into
`data/boundaries/regions.json`; you will see `[boundaries] wrote ...` in the backend console. The AOI panel then lists ~175
countries with exact outlines and a state/province dropdown. If the download is blocked, the app falls back to approximate boxes
for ~50 countries and prints how to fix it: `python scripts/fetch_boundaries.py`.

## Re-train from the raw NASA files
```bash
# copy/unzip DL_FIRE_*.zip CSVs into data/raw/   (fire_archive_M-C61_*.csv, *_SV-C2_*, *_J1V-C2_*, *_J2V-C2_*)
python -m ml.run_pipeline --force           # ~7 min on 1 CPU / 3 GB RAM for 46 M hotspots
python -m unittest discover -s backend/tests -v
```
**Add older MODIS years (2000-2011, and 2012-2024) to `data/raw` and re-run.** That is the period where the VIIRS-scale
conversion actually produces the output: before VIIRS existed the harmonized series is the converted MODIS record. With more than one
season the calendar also switches from the single-season rolling baseline to a true multi-year seasonal climatology (>= 2 seasons).

## Method in one paragraph
Hotspots are quality-filtered (MODIS confidence >= 30, VIIRS not "low", vegetation-fire type only) and aggregated to 0.25 deg cells
per day and satellite. Counts/FRP are normalised **per observing satellite** so constellation changes do not create fake trends.
On every cell-day where both families observed and MODIS detected fire, a gradient-boosting model learns
`E[VIIRS count/FRP per satellite | MODIS statistics, latitude]` (log target + binned mean calibration so sums are unbiased).
VIIRS also detects small fires in cells where MODIS detects nothing (37 % of all VIIRS detections and 28 % of FRP in the supplied data);
in a MODIS-only period those cells have no record, so the model output is multiplied by a per-latitude **coverage-gap factor**
`g = sum(VIIRS, all cells) / sum(VIIRS, cells MODIS saw)` measured on the overlap period.
Harmonized value = N_ref x VIIRS-per-satellite where VIIRS observed (N_ref = 3), N_ref x f(MODIS) x g where only MODIS observed.
Calendar statistics (critical periods, anomalies, early-warning phase) are computed on the harmonized series.

## Results on the supplied data (Jan 1 - Oct 1 2025, 46.2 M hotspots -> 37.6 M after QC)
Trained on 2025-01-01..07-26, tested on unseen 2025-08-02..10-01 (details in the app: Cross-Sensor Analytics). Every method predicts VIIRS
from the cells where MODIS detected fire and is compared with the **true VIIRS block total, including the cells MODIS missed**.
Baselines get one global coverage factor, the ML model a latitude-band one.

| Hotspot counts | total bias | median error (5 deg x week) | corr (log) | cell-day R2 |
|---|---|---|---|---|
| Raw MODIS | -88.4 % | 88.9 % | 0.929 | 0.01 |
| Global scale factor | +1.6 % | **31.7 %** | 0.918 | 0.48 |
| Power law | -26.7 % | 41.7 % | 0.926 | 0.48 |
| **ML harmonizer** | -2.8 % | 36.7 % | 0.921 | **0.58** |

| FRP (MW) | total bias | median error (5 deg x week) | corr (log) | cell-day R2 |
|---|---|---|---|---|
| Raw MODIS | -53.4 % | 63.3 % | 0.912 | 0.33 |
| Global scale factor | -2.0 % | 42.8 % | 0.904 | -0.20 |
| Power law | -49.2 % | 54.2 % | 0.908 | 0.44 |
| **ML harmonizer** | -9.1 % | **34.3 %** | 0.898 | **0.56** |

7-day forecast vs persistence (held-out): R2 0.55 vs 0.38, surge-detection AUC 0.756 vs 0.741.

End-to-end check of the MODIS-only path: with VIIRS hidden from 2025-08-02 on, the harmonized series reached 98 % of the real VIIRS
total (weekly global ratio 0.95-1.02). The shipped models had seen those days in their final refit, so treat this as a plumbing check, not as validation.

## Honest limitations
* **On the supplied data the harmonized series equals raw VIIRS.** All four satellites flew in 2025, so VIIRS is observed everywhere and is used as is. The model only
  shapes the output in MODIS-only periods (before 2012), which are not in the supplied archives. Add older MODIS data to see the conversion at work.
* **Converting MODIS to VIIRS is the harder direction.** MODIS cannot see small fires, so a cell where MODIS reports nothing is a blind spot. The coverage factor repairs the
  aggregate, not individual cells: regional totals can still be off (e.g. the Amazon preset: converted MODIS is 26 % above real VIIRS, over 39 weeks).
* **Counts: ML does not beat the plain scale factor on weekly regional totals** (36.7 % vs 31.7 % median error). It wins per cell-day (R2 0.58 vs 0.48) and on FRP (34.3 % vs 42.8 %).
  Nearly all of its skill comes from `log_m_cnt` and `log_m_frp`; latitude adds a little, the other features nothing.
* **Features dropped.** The MODIS-side features are count, FRP, mean FRP, number of satellites and latitude. Max FRP, night fraction and high-confidence fraction were removed: they are not
  stored in the shipped cell-day table, and they had ~zero importance in the earlier VIIRS->MODIS model. `s1_aggregate.py` still computes them if you want to add them back in `features.py`.
* **Coverage factors were measured on Jan-Jul and tested on Aug-Oct** (one season), so their seasonal stability is untested.
* **How the shipped models were produced:** the raw FIRMS CSVs were not available, so `ml/s2-s4` were run on a platform-level table rebuilt from the shipped `harmonized_cellday.npz`
  (family sums split evenly over the satellites of each family, which reproduces the family totals and the per-day satellite counts exactly). Re-run `python -m ml.run_pipeline --force`
  on the real CSVs to regenerate everything from source; expect small differences.
* **Thresholds were rescaled.** Count thresholds in the calendar and early-warning logic (critical-period floor, "no recent activity", surge minimum, ...) were tuned on the old MODIS-equivalent unit and
  are multiplied by `THRESHOLD_SCALE = 13/3 ≈ 4.33` (the old 13x VIIRS-scale factor divided by the former 3-satellite multiplier; measured SNPP/MODIS ratio on overlap days is 4.7) so behaviour is unchanged. They are heuristics: revisit them if you change the unit.
* The 2025 data has all four satellites flying, so the constellation-change normalisation is implemented but not exercised.
* The 7-day forecast is for cells that burned in the previous 28 days; it cannot predict ignitions in quiet cells, and is only a modest improvement over persistence. It is an aid for monitoring, not an operational warning system.
* The multi-year seasonal climatology code path is unit-tested on synthetic data, not on real multi-year data.
* The border download, and the country/state selector with exact outlines, were tested with synthetic Natural-Earth-style files only. Map base tiles come from OpenStreetMap (needs internet).
* The React app changes in this edition were reviewed and bracket-checked but **not compiled or rendered** (no network to run `npm install`). Run `npm start` and check the Lab,
  Cross-Sensor Analytics and "Harmonization Math" views first.

## What changed from the MODIS-scale edition
| Area | Change |
|---|---|
| `ml/features.py` | features computed from MODIS statistics; 6 inputs |
| `ml/coverage.py` (new) | per-latitude coverage-gap factor |
| `ml/s2_train_harmonizer.py` | inputs/targets swapped; baselines refit as V from M; evaluation against true VIIRS block totals; new `coverage_gap` metrics |
| `ml/s3_build_harmonized.py` | VIIRS observed -> used as is; MODIS-only -> converted; stores `c_cnt` / `c_frp` (MODIS converted, used for validation) |
| `ml/s4_train_risk.py`, `calendar_stats.py`, `risk_service.py` | count thresholds scaled by `THRESHOLD_SCALE`; risk model retrained on the SNPP-scale series (run `python -m ml.s4_train_risk` once in your own environment) |
| `harmonizer_service.py`, `/api/harmonize/predict` | input `modis_count, modis_frp, modis_platforms, lat`; output `viirs_equivalent`, `coverage_factor`, ... |
| `analytics_service.py` | `agreement_with_viirs` (raw MODIS and converted MODIS vs VIIRS) |
| Frontend | Lab inputs, analytics tiles/charts, validation table, math modal, labels and units |
