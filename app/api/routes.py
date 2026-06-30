"""
API routes: REST snapshot endpoints, the live WebSocket feed, and per-lane
MJPEG video streaming (so the dashboard's four video panels show real bounding
boxes without needing WebRTC).
"""
from __future__ import annotations

import asyncio

import cv2
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.ws_manager import manager
from app.core.config import LANE_NAMES, settings
from app.core.logging_config import get_logger
from app.core.video_engine import engine

logger = get_logger(__name__)
router = APIRouter()


@router.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "app": settings.app_name, "environment": settings.environment}


@router.get("/api/state")
async def get_state() -> JSONResponse:
    """One-shot REST snapshot of the full intersection state - useful for
    initial page load before the WebSocket connects, or for polling clients."""
    state = engine.get_intersection_state()
    if state is None:
        return JSONResponse({"detail": "Engine not yet initialized"}, status_code=503)
    return JSONResponse(content=state.model_dump(mode="json"))


@router.get("/api/lanes")
async def get_lanes() -> dict:
    return {"lanes": list(LANE_NAMES)}


@router.websocket("/ws/intersection")
async def intersection_ws(websocket: WebSocket) -> None:
    """Pushes the full intersection state to connected dashboards at
    `settings.ws_broadcast_hz`. The connection is read-light: clients aren't
    expected to send anything, but we still consume incoming messages so the
    socket doesn't fill its receive buffer, and to detect disconnects promptly."""
    await manager.connect(websocket)
    try:
        while True:
            await asyncio.sleep(1.0 / settings.ws_broadcast_hz)
            state = engine.get_intersection_state()
            if state is not None:
                await websocket.send_text(state.model_dump_json())
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("WebSocket error")
    finally:
        await manager.disconnect(websocket)


async def _mjpeg_generator(lane: str):
    boundary = b"--frame"
    stream_interval = 1.0 / max(1, settings.target_fps)
    while True:
        frame = engine.get_lane_frame(lane)
        if frame is None:
            await asyncio.sleep(stream_interval)
            continue
        ok, jpeg = await asyncio.to_thread(
            lambda: cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        )
        if not ok:
            await asyncio.sleep(stream_interval)
            continue
        yield (
            boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        )
        await asyncio.sleep(stream_interval)


@router.get("/api/video/{lane}")
async def video_feed(lane: str) -> StreamingResponse:
    """MJPEG stream of the annotated (bounding-box-drawn) frames for one lane.
    Consumed directly as an <img src="/api/video/north"> in the frontend -
    no WebRTC/HLS complexity needed for a 4-camera intersection dashboard."""
    if lane not in LANE_NAMES:
        return JSONResponse({"detail": f"Unknown lane '{lane}'"}, status_code=404)
    return StreamingResponse(
        _mjpeg_generator(lane), media_type="multipart/x-mixed-replace; boundary=frame"
    )
