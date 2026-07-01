"""
API routes for the batch upload-and-analyze flow.

POST /api/analyze         - upload 4 videos, start a batch job, return job_id
GET  /api/jobs/{job_id}   - poll job status + progress
GET  /api/results/{job_id}/{lane} - stream the annotated output video for one lane
GET  /api/health          - health check
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import aiofiles
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.config import LANE_NAMES
from app.core.job_models import Job, JobStatus, LaneProgress
from app.core.job_runner import job_store, submit_job
from app.core.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter()

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 200


@router.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/api/analyze")
async def analyze(
    north: UploadFile = File(...),
    south: UploadFile = File(...),
    east: UploadFile = File(...),
    west: UploadFile = File(...),
) -> JSONResponse:
    """
    Accept 4 uploaded video files (one per lane), save them to disk,
    kick off a background batch job, and immediately return the job_id.
    The client polls /api/jobs/{job_id} to track progress.
    """
    uploads = {"north": north, "south": south, "east": east, "west": west}
    job_id = str(uuid.uuid4())
    job_upload_dir = UPLOAD_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)

    video_paths: dict[str, str] = {}
    for lane, upload in uploads.items():
        suffix = Path(upload.filename or "video.mp4").suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type for {lane}: {suffix}")

        size_mb = 0
        dest = job_upload_dir / f"{lane}{suffix}"
        async with aiofiles.open(dest, "wb") as f:
            while chunk := await upload.read(1024 * 1024):  # 1MB chunks
                size_mb += len(chunk) / (1024 * 1024)
                if size_mb > MAX_UPLOAD_MB:
                    raise HTTPException(status_code=413, detail=f"{lane} video exceeds {MAX_UPLOAD_MB}MB limit")
                await f.write(chunk)
        video_paths[lane] = str(dest)
        logger.info("Saved %s upload: %s (%.1fMB)", lane, dest, size_mb)

    job = Job(job_id=job_id)
    for lane in LANE_NAMES:
        job.lane_progress[lane] = LaneProgress(lane=lane)

    submit_job(job, video_paths)
    return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202)


@router.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    """Poll job status and progress. Returns full results when status==done."""
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(job.model_dump(mode="json"))


@router.get("/api/results/{job_id}/{lane}")
async def stream_result_video(job_id: str, lane: str) -> StreamingResponse:
    """Stream the annotated output video for one lane as an MP4."""
    if lane not in LANE_NAMES:
        raise HTTPException(status_code=400, detail=f"Unknown lane: {lane}")

    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(status_code=409, detail="Job not finished yet")

    lane_summary = job.results and job.results.lanes.get(lane)
    if not lane_summary or not lane_summary.output_video_path:
        raise HTTPException(status_code=404, detail=f"No output video for lane {lane}")

    video_path = Path(lane_summary.output_video_path)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Output video file not found on disk")

    file_size = video_path.stat().st_size

    async def video_stream():
        async with aiofiles.open(video_path, "rb") as f:
            while chunk := await f.read(1024 * 64):
                yield chunk

    return StreamingResponse(
        video_stream(),
        media_type="video/mp4",
        headers={
            "Content-Length": str(file_size),
            "Content-Disposition": f'attachment; filename="{lane}_annotated.mp4"',
            "Accept-Ranges": "bytes",
        },
    )
