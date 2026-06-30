"""
Module 6: Emergency Vehicle Detection & Override.

Detects ambulance/fire_truck/police_vehicle classes among a lane's current
tracks and decides whether the intersection should enter "emergency mode" -
forcing the affected lane to green and holding all others red until the
emergency vehicle clears the intersection.

Tie-breaking policy (per the brief): if multiple emergency vehicles are present
in different lanes simultaneously, prioritize whichever is closest to its stop
line; if that's a tie (or undeterminable), fall back to first-detected
(FIFO) using `first_seen_at`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.models import EMERGENCY_CLASSES, TrackedObject

logger = get_logger(__name__)


@dataclass
class EmergencyEvent:
    lane: str
    track_id: int
    cls_name: str
    distance_to_line_px: float
    first_seen_at: float


@dataclass
class EmergencyDetector:
    """One instance per lane. Tracks emergency-vehicle presence and, once a
    vehicle is no longer seen, waits a short grace period before declaring the
    emergency cleared (so a single missed detection frame doesn't bounce the
    signal in and out of emergency mode)."""

    lane: str
    _active_events: dict[int, EmergencyEvent] = field(default_factory=dict)
    _last_seen_at: dict[int, float] = field(default_factory=dict)

    def update(
        self,
        tracks: list[TrackedObject],
        line_px: float,
        axis: str,
    ) -> list[EmergencyEvent]:
        now = time.time()
        seen_ids = set()

        for t in tracks:
            if t.cls_name not in EMERGENCY_CLASSES:
                continue
            seen_ids.add(t.track_id)
            cx, cy = t.centroid
            pos = cy if axis == "horizontal" else cx
            distance = abs(line_px - pos)

            if t.track_id not in self._active_events:
                self._active_events[t.track_id] = EmergencyEvent(
                    lane=self.lane,
                    track_id=t.track_id,
                    cls_name=t.cls_name,
                    distance_to_line_px=distance,
                    first_seen_at=now,
                )
                logger.warning(
                    "Emergency vehicle detected: lane=%s class=%s track_id=%s",
                    self.lane, t.cls_name, t.track_id,
                )
            else:
                self._active_events[t.track_id].distance_to_line_px = distance
            self._last_seen_at[t.track_id] = now

        # Drop events not seen within the grace period (vehicle has cleared, or
        # detection briefly dropped a frame - the grace period absorbs jitter).
        expired = [
            tid for tid, last in self._last_seen_at.items()
            if now - last > settings.emergency_clear_grace_seconds
        ]
        for tid in expired:
            self._active_events.pop(tid, None)
            self._last_seen_at.pop(tid, None)
            logger.info("Emergency vehicle cleared: lane=%s track_id=%s", self.lane, tid)

        return list(self._active_events.values())

    @property
    def has_active_emergency(self) -> bool:
        return len(self._active_events) > 0

    def primary_event(self) -> EmergencyEvent | None:
        """The single event this lane should report (closest to the line)."""
        if not self._active_events:
            return None
        return min(self._active_events.values(), key=lambda e: (e.distance_to_line_px, e.first_seen_at))


def select_global_emergency_lane(events_by_lane: dict[str, EmergencyEvent | None]) -> str | None:
    """Given each lane's primary emergency event (or None), pick the single lane
    that should receive the system-wide emergency override, per the brief's
    tie-break policy: closest-to-stop-line first, then first-detected (FIFO)."""
    candidates = [(lane, e) for lane, e in events_by_lane.items() if e is not None]
    if not candidates:
        return None
    lane, _ = min(candidates, key=lambda pair: (pair[1].distance_to_line_px, pair[1].first_seen_at))
    return lane
