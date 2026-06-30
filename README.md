---
title: TrafficAI Backend
emoji: 🚦
colorFrom: red
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# TrafficAI — Backend (FastAPI + YOLOv8)

This Space runs the TrafficAI intersection-control backend: 4-lane video
processing, detection/tracking/counting, the autonomous priority scheduler,
and a REST + WebSocket API.

It is a **CPU-only free-tier deployment** — expect low FPS (the four lanes are
sharing 2 vCPUs for YOLOv8 inference). This is fine for demoing the decision
logic and dashboard; it is not representative of real-time performance, which
needs a GPU.

## Endpoints
- `GET /api/health`
- `GET /api/state` — full intersection snapshot
- `GET /api/video/{lane}` — MJPEG stream (north/south/east/west)
- `WS /ws/intersection` — live state push

## Frontend
The dashboard is deployed separately (e.g. on Vercel) and points at this
Space's URL. See the main repo's `docs/DEPLOYMENT_FREE.md`.

## Demo videos
This Space ships with short looping placeholder clips in `videos/` so it runs
out of the box. Swap them for your own footage by replacing the files (see
`backend/videos/README.md`) and pushing again.
