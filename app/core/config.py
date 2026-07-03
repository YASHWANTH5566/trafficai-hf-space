"""
Central configuration for the Intelligent Adaptive Traffic Signal Control System.

All tunable parameters live here so that the detection pipeline, decision engine,
and emergency handler never hard-code magic numbers. Every value can be overridden
with an environment variable (or a `.env` file) without touching code, which is
what lets the rule-based scheduler in `decision/` be swapped for a learned
(reinforcement-learning) policy later without changing anything upstream of it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[3]  # backend/app/core -> backend -> TrafficAI

LaneName = Literal["north", "south", "east", "west"]
LANE_NAMES: tuple[LaneName, ...] = ("north", "south", "east", "west")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__", extra="ignore")

    # ---- General ----
    app_name: str = "TrafficAI"
    environment: Literal["development", "production"] = "development"
    log_level: str = "INFO"
    log_dir: Path = BASE_DIR / "backend" / "logs"

    # ---- Video sources ----
    # Each entry can be a file path, an RTSP/HTTP stream URL, or a webcam index (as string "0").
    video_north: str = "videos/north.mp4"
    video_south: str = "videos/south.mp4"
    video_east: str = "videos/east.mp4"
    video_west: str = "videos/west.mp4"
    video_loop: bool = True  # loop sample video files for continuous demo operation
    frame_width: int = 960
    frame_height: int = 540
    target_fps: int = 15  # processing target; detection is the bottleneck, not capture

    # ---- Detection ----
    model_weights: str = "models/yolov8s.pt"
    device: str = "cpu"  # "cpu", "cuda:0", "mps", etc. Set TRAFFICAI_DEVICE=cuda:0 for GPU.
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    # Map COCO / fine-tuned class names to the categories this system reasons about.
    # A custom-trained model (recommended for ambulance/fire-truck/police/auto-rickshaw)
    # should emit these exact label strings; this dict lets you remap if it doesn't.
    vehicle_classes: tuple[str, ...] = (
        "car", "bus", "truck", "motorcycle", "auto_rickshaw",
        "ambulance", "fire_truck", "police_vehicle",
    )
    emergency_classes: tuple[str, ...] = ("ambulance", "fire_truck", "police_vehicle")
    free_left_classes: tuple[str, ...] = ()  # classes ignored entirely (e.g. pedestrians) - none by default

    # ---- Tracking (ByteTrack) ----
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    track_match_thresh: float = 0.8
    track_buffer_frames: int = 30  # how long to keep a lost track alive before dropping it

    # ---- Counting line ----
    # Fractional position (0-1) of the counting line along the frame, measured from the
    # top for vertical-approach lanes or from the left for horizontal-approach lanes.
    # A vehicle is counted the first time its tracked centroid crosses this line in the
    # direction of travel. Stored as a fraction so it scales with any frame resolution.
    counting_line_position: float = 0.6

    # ---- Queue / density estimation ----
    # Real-world metres represented by the visible lane segment, used to convert
    # pixel-space occupancy into an approximate queue length in metres.
    lane_visible_length_m: float = 80.0
    avg_vehicle_length_m: float = 5.0  # used for density-from-count fallback when no segmentation

    # ---- Priority scoring weights ----
    # Priority = w_count * count + w_wait * wait_seconds + w_queue * queue_metres + emergency_bonus
    weight_vehicle_count: float = 0.5
    weight_waiting_time: float = 0.3
    weight_queue_length: float = 0.2
    emergency_bonus: float = 1000.0

    # ---- Green time calculation ----
    min_green_seconds: int = 15
    max_green_seconds: int = 90
    seconds_per_vehicle: float = 2.0
    yellow_seconds: int = 3
    all_red_seconds: int = 1  # brief all-red clearance interval between phases

    # ---- Starvation prevention ----
    max_wait_seconds: int = 180
    starvation_priority_boost: float = 500.0

    # ---- Emergency handling ----
    emergency_clear_grace_seconds: float = 2.0  # time with no emergency detection before exiting emergency mode

    # ---- WebSocket / API ----
    ws_broadcast_hz: float = 5.0
    # Accept either a JSON array string (["https://x.vercel.app"]) or a plain
    # comma-separated URL list (https://x.vercel.app,https://y.vercel.app)
    # so the HF Space Variables UI works without needing JSON syntax.
    cors_origins_str: str = "http://localhost:5173,http://localhost:3000"

    @property
    def cors_origins(self) -> list[str]:
        raw = self.cors_origins_str.strip()
        # If it looks like a JSON array, parse it
        if raw.startswith("["):
            import json
            try:
                return json.loads(raw)
            except Exception:
                pass
        # Otherwise treat as comma-separated
        return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]

    @property
    def video_sources(self) -> dict[LaneName, str]:
        return {
            "north": self.video_north,
            "south": self.video_south,
            "east": self.video_east,
            "west": self.video_west,
        }


settings = Settings()
