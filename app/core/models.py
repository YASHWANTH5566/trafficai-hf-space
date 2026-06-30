"""
Shared data models used across the detection, tracking, decision, and API layers.

Keeping these as plain Pydantic models (rather than passing dicts around) gives
every module a typed contract, which matters a lot once the rule-based scheduler
in `decision/scheduler.py` is eventually swapped for a learned policy: the RL
agent's observation/action space can be built directly from `LaneState`.
"""
from __future__ import annotations

import time
from enum import Enum

from pydantic import BaseModel, Field

from app.core.config import LaneName


class SignalColor(str, Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"


class VehicleClass(str, Enum):
    CAR = "car"
    BUS = "bus"
    TRUCK = "truck"
    MOTORCYCLE = "motorcycle"
    AUTO_RICKSHAW = "auto_rickshaw"
    AMBULANCE = "ambulance"
    FIRE_TRUCK = "fire_truck"
    POLICE_VEHICLE = "police_vehicle"


EMERGENCY_CLASSES = {VehicleClass.AMBULANCE, VehicleClass.FIRE_TRUCK, VehicleClass.POLICE_VEHICLE}


class Detection(BaseModel):
    """A single detected object in one frame, post-NMS, pre-tracking."""
    cls_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class TrackedObject(BaseModel):
    """A detection bound to a persistent track ID by ByteTrack, for one frame."""
    track_id: int
    cls_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    counted: bool = False  # whether this track has already crossed the counting line

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class LaneState(BaseModel):
    """Everything the decision engine and dashboard need to know about one lane,
    refreshed every processed frame."""
    lane: LaneName
    vehicle_count_in_frame: int = 0
    cumulative_count: int = 0
    counts_by_class: dict[str, int] = Field(default_factory=dict)
    queue_length_m: float = 0.0
    density_pct: float = 0.0
    waiting_time_s: float = 0.0
    priority_score: float = 0.0
    has_emergency: bool = False
    emergency_class: str | None = None
    signal: SignalColor = SignalColor.RED
    green_remaining_s: float = 0.0
    fps: float = 0.0
    last_updated: float = Field(default_factory=time.time)
    tracks: list[TrackedObject] = Field(default_factory=list)


class IntersectionState(BaseModel):
    """Aggregate snapshot of the whole intersection, broadcast over WebSocket."""
    lanes: dict[LaneName, LaneState]
    active_green: LaneName | None
    next_green: LaneName | None
    phase_countdown_s: float = 0.0
    emergency_active: bool = False
    emergency_lane: LaneName | None = None
    total_vehicles_processed: int = 0
    average_wait_s: float = 0.0
    system_mode: str = "AUTONOMOUS"
    timestamp: float = Field(default_factory=time.time)
