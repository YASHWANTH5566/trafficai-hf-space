"""Batch analysis job models."""
from __future__ import annotations

import time
import uuid
from enum import Enum

from pydantic import BaseModel, Field

from app.core.models import SignalColor


class JobStatus(str, Enum):
    QUEUED     = "queued"
    PROCESSING = "processing"
    DONE       = "done"
    ERROR      = "error"


class LaneProgress(BaseModel):
    lane: str
    status: JobStatus = JobStatus.QUEUED
    frames_processed: int = 0
    total_frames: int = 0
    progress_pct: float = 0.0
    error_message: str | None = None


class SignalChangeEvent(BaseModel):
    timestamp_s: float
    lane: str
    signal: SignalColor
    reason: str
    priority_score: float = 0.0


class LaneSummary(BaseModel):
    lane: str
    total_vehicles: int = 0
    counts_by_class: dict[str, int] = Field(default_factory=dict)
    peak_vehicle_count: int = 0
    avg_vehicle_count: float = 0.0
    peak_queue_length_m: float = 0.0
    avg_queue_length_m: float = 0.0
    peak_density_pct: float = 0.0
    avg_density_pct: float = 0.0
    total_green_time_s: float = 0.0
    total_red_time_s: float = 0.0
    times_given_green: int = 0
    max_waiting_time_s: float = 0.0
    average_priority_score: float = 0.0
    emergency_events: int = 0
    video_duration_s: float = 0.0
    frames_processed: int = 0
    output_video_path: str | None = None
    # runtime helper — not serialised as a meaningful stat
    elapsed_s: float = 0.0


class JobResults(BaseModel):
    lanes: dict[str, LaneSummary] = Field(default_factory=dict)
    signal_timeline: list[SignalChangeEvent] = Field(default_factory=list)
    total_vehicles_processed: int = 0
    total_simulated_duration_s: float = 0.0
    overall_average_wait_s: float = 0.0
    processing_wall_time_s: float = 0.0


class Job(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.QUEUED
    created_at: float = Field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    current_lane: str | None = None
    lane_progress: dict[str, LaneProgress] = Field(default_factory=dict)
    overall_progress_pct: float = 0.0
    results: JobResults | None = None
    error_message: str | None = None
