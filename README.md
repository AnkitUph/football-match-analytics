# Football Match Analytics

A full-stack web application for uploading broadcast football match footage and automatically generating player and ball tracking data, 2D pitch coordinates, team and player statistics, tactical heatmaps, annotated match video, and downloadable reports. The project pairs a Django 5.2 + MySQL + Celery/Redis web platform with a 7-stage, OpenVINO-accelerated computer-vision pipeline.

> **Project status:** Final-year engineering project. All 7 AI pipeline stages, Clean Club web UI, security ownership controls, exports, and 57 automated tests (`16` AI unit tests + `41` Django tests) are complete and verified zero-shot across four leagues (Premier League, UEFA Champions League, Germany Bundesliga, and La Liga). Because broadcast vision analytics are inherently probabilistic, results should be reviewed as analysis aids rather than official Opta match records.

## Features

### Web platform & match management

- **Clean Club UI:** Crisp light SaaS design (`#f5f7fa` canvas, `#ffffff` cards & full light left sidebar, `#2f5bea` royal-blue accent) across all pages and email templates.
- Account registration with Gmail SMTP email verification, login, profile management, and strict per-user match ownership enforcement.
- **Teams & Kit Library:** Add, view, and edit existing clubs (colors, logo, league, country, stadium, coach, founded year).
- Match upload wizard with match metadata, team/lineup entry, and automatic broadcast kit-color extraction.
- Asynchronous Celery + Redis processing with live progress tracking, plus one-click **Retry** and **Delete** actions.
- Match results dashboard, side-by-side team comparison, interactive pitch calibration UI, track-to-player identification UI, tactical player heatmaps, and manual goal review/editing.
- Full export suite: **PDF** match reports, **JSON** and **CSV** analytics exports, annotated MP4 playback, and highlight clip export.

### 7-stage AI vision pipeline (`ai_engine/`)

1. **Stage 1 — Object Detection (`stage1_detection/`):** Ultralytics YOLO (OpenVINO FP16 on Intel GPU / CPU fallback) detecting players, goalkeepers, referees, and the ball.
2. **Stage 2 — Tracking & Stitching (`stage2_tracking/`):** ByteTrack multi-object tracking paired with a Deep-EIoU + mean-vector appearance + jersey-anchored tracklet stitcher to bridge camera cuts and occlusions.
3. **Stage 3 — Team Re-ID & Jersey OCR (`stage3_team_reid/`):**
   - `facebook/dinov2-small` visual embeddings accelerated via OpenVINO on Intel GPU (`52.4×` faster than CPU, `cos_sim = 0.999996`).
   - Perceptual CIE-L\*a\*b\* kit classification with green-kit awareness and a **DINOv2-backed 75% imbalance self-healing guardrail**.
   - Legibility-gated, lineup-whitelisted Jersey Number OCR for automatic player-to-track linking.
4. **Stage 4 — Ball Tracking (`stage4_ball_tracking/`):** Ball detection filtering and trajectory gap interpolation.
5. **Stage 5 — Pitch Homography & Calibration (`stage5_pitch_mapping/`):** Automatic dense 15-second offline pitch keypoint re-anchoring (`pitch_keypoints_best.pt`) with optical-flow homography propagation to map pixel coordinates onto a standard 105m × 68m pitch.
6. **Stage 6 — Event Detection & Hybrid Goal Verification (`stage6_event_detection/`):**
   - **T-DEED** deep-learning ball action spotter accelerated via OpenVINO on Intel GPU (`1.7×` speedup, `cos_sim = 1.000000`) with content-hashed video caching and **possession-continuity pass fusion**.
   - **Hybrid Multi-Modal Goal Verifier** (`goal_verifier.py`) combining automatic broadcast scorebug OCR delta detection (supporting both 3-letter codes and full/wide club names across leagues), FFmpeg audio crowd-roar peak analysis, center-circle kickoff reset fallback, and an open-play goalkeeper attribution guardrail.
   - Real-time computed possession, passes, pass accuracy, deduplicated shots, xG, corners, clearances, distance covered, **0.5s sustained sprint top speed**, and algorithmic player ratings (zero fabricated placeholder stats).
7. **Stage 7 — Annotated Video Rendering (`stage7_visualization/`):** Broadcast-style annotated MP4 generation with team-colored tracking overlays, player labels, and ball trails via deadlock-safe FFmpeg piping.

## Cross-league validation results

Verified end-to-end on real SoccerNet 720p broadcast matches across **four different leagues**, stadiums, and broadcast scorebug styles (`4/4` exact scores, `0` false-positive goals):

| Match & Competition | Segment | Real Score | AI Score | Highlights |
|---|---|---|---|---|
| **Chelsea vs Burnley** (Premier League) | Full 1st Half (45m) | `1 – 0` | **`1 – 0`** | Exact score (`#19 Diego Costa`), `53.3% / 46.7%` possession, `256/447` vs `177/370` passes, `4` corners, full 45m annotated video |
| **AS Roma vs Barcelona** (UEFA Champions League) | `18:00–33:00` (15m) | `1 – 1` | **`1 – 1`** | Exact home & away goals (min 2 `#9 Luis Suarez` & min 12 Roma), `37.2% / 62.8%` possession (real `30% / 70%`), `104` fused passes, `52.7% / 47.3%` team split |
| **Bayern Munich vs Bayer Leverkusen** (Bundesliga) | `15:00–30:00` (15m) | `1 – 0` | **`1 – 0`** | Exact score & exact goal minute (min 11), `185` fused passes (`104` FCB vs `81` B04), `4` shots (real `3`), `0/0` corners, wide Bundesliga scorebug auto-located |
| **Real Madrid vs Real Betis** (La Liga) | `00:00–12:00` (12m) | `1 – 0` | **`1 – 0`** | Exact score & goal minute, exact `3/3` shots on target, `25/25` pitch anchors |

### Known limitations

- **Green-and-white striped kits vs. all-white under split sun/shadow:** Color-only torso medians can blend white stripes and grass-green hues on half-shadowed pitches (observed on Real Betis vs. Real Madrid), whereas solid contrasting kits under uniform lighting achieve near-50/50 tracking balance.
- **Player identity over long broadcasts:** Frequent camera cuts fragment long tracks; automated Jersey OCR and formation-slot aggregation reduce manual work, but manual confirmation in `/identify/` remains available for 100% attribution.
- **Heuristic micro-events:** Shot/corner/pass counts are vision estimates and can differ slightly from official human-annotated feeds.

Full milestone history is recorded in [Project Completion Guide](project_completion_guide.txt).

## Technology

- **Web application:** Python 3.11, Django 5.2, HTML/CSS/JavaScript
- **Background jobs:** Celery with Redis
- **Database:** MySQL 8.4
- **Computer vision & AI:** OpenCV, PyTorch, Ultralytics YOLO, OpenVINO (Intel GPU / CPU auto-detection), Hugging Face `dinov2-small`, T-DEED, EasyOCR, FFmpeg
- **Runtime:** Docker Compose

## Run locally with Docker Compose

### Requirements

- Docker Engine and the Docker Compose plugin.
- Optional Intel GPU acceleration: `/dev/dri` is passed into `web` and `celery_worker` in [docker-compose.yml](docker-compose.yml). On hosts without `/dev/dri`, remove the `devices` block and the pipeline will automatically fall back to CPU.

### Setup

1. Copy the example environment file and configure it:

   ```bash
   cp .env.example .env
   ```

   Configure the database settings in `.env`:

   ```dotenv
   DB_NAME=football_db
   DB_USER=football_user
   DB_PASSWORD=football_password
   DB_HOST=db
   DB_PORT=3306
   ```

   Replace `SECRET_KEY`, set `ALLOWED_HOSTS`, and optionally configure email credentials. Do not commit `.env`.

2. Build and start the stack (`web`, `celery_worker`, `db`, `redis`):

   ```bash
   docker compose up --build -d
   ```

3. Apply database migrations:

   ```bash
   docker compose exec web python manage.py migrate
   ```

4. Open [http://localhost:8000](http://localhost:8000) and register an account.

5. To create an admin user:

   ```bash
   docker compose exec web python manage.py createsuperuser
   ```

## Running tests

The project includes **57 automated tests** (`16` AI engine pytest tests + `41` Django web/security/task tests with isolated temporary `MEDIA_ROOT`):

```bash
docker compose exec -T web pytest ai_engine/tests/ -q
docker compose exec -T web python manage.py test --verbosity=1
```

## Useful routes

| Route | Purpose |
| --- | --- |
| `/` | Dashboard |
| `/accounts/register/` | Create an account |
| `/accounts/login/` | Sign in |
| `/matches/upload/` | Upload a match |
| `/matches/detect-kit-colors/` | Automatic kit-color extraction endpoint |
| `/matches/<match-id>/processing/` | Live processing status page |
| `/matches/<match-id>/results/` | Match results, charts, and exports |
| `/matches/<match-id>/calibrate/` | Interactive pitch calibration |
| `/matches/<match-id>/identify/` | Link detected tracks to lineup players |
| `/players/` | Player directory and stats |
| `/teams/` | Team directory and stats |

Match-specific routes also support team comparison, player heatmaps, goal editing, Retry/Delete, PDF reports, JSON/CSV exports, and video clip export (using UUID match IDs).

## Repository layout

```text
apps/
  accounts/       Registration, login, profile, and account flows
  analytics/      Team & player statistics models and services
  dashboard/      Main dashboard
  matches/        Match upload, Celery tasks, results, calibration, and exports
  players/        Player pages and statistics
  reports/        PDF report generation
  teams/          Team pages and statistics
ai_engine/
  stage1_detection/      YOLO OpenVINO object detection
  stage2_tracking/       ByteTrack + Deep-EIoU tracklet stitcher
  stage3_team_reid/      DINOv2 OpenVINO embeddings, kit clustering, Jersey OCR
  stage4_ball_tracking/  Ball detection and gap interpolation
  stage5_pitch_mapping/  Pitch keypoint homography & coordinate projection
  stage6_event_detection/ T-DEED OpenVINO action spotter & Hybrid Goal Verifier
  stage7_visualization/  Annotated video rendering
  tests/                 Unit tests for AI pipeline stages
config/           Django project settings and URL configuration
scripts/          Evaluation, benchmarking, and SoccerNet helper scripts
static/           Frontend CSS/JS assets
templates/        Django HTML templates
```
