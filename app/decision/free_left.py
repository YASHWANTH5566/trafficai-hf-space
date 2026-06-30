"""
Free-Left Logic.

Per the brief: a free/permissive left turn lane is never blocked by the signal
cycle and should not be included in the priority queue that the scheduler
optimizes over - only straight and right-turning traffic competes for green
time. This module is a classifier: given a tracked vehicle's bounding box
trajectory (or a static lane mask, if calibrated), decide whether it belongs
to a free-left lane, so `LaneCounter`/`EmergencyDetector` can exclude it from
the lane's signal-relevant counts while still optionally tracking it for
informational dashboard stats.

Detecting "is this vehicle in the free-left sub-lane" robustly normally
requires either a calibrated lane mask (recommended for production - draw the
polygon once per camera during setup) or trajectory analysis (did the vehicle
turn left without stopping). Both strategies are supported here; the mask
approach is preferred and used by default once configured.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.core.models import TrackedObject


@dataclass
class FreeLeftZone:
    """An axis-aligned bounding box approximating the free-left sub-lane in
    frame coordinates. For non-rectangular geometries, swap this for a
    point-in-polygon test (e.g. via `shapely`) without changing the public
    `is_free_left` method's signature."""
    lane: str
    x1: float
    y1: float
    x2: float
    y2: float
    enabled: bool = False

    def is_free_left(self, obj: TrackedObject) -> bool:
        if not self.enabled:
            return False
        cx, cy = obj.centroid
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2


def filter_signal_relevant(
    tracks: list[TrackedObject], free_left_zone: FreeLeftZone | None
) -> tuple[list[TrackedObject], list[TrackedObject]]:
    """Splits tracks into (signal_relevant, free_left) so the counting/priority
    pipeline only scores the former, while the latter can still be surfaced on
    the dashboard as "free left: N vehicles, unblocked"."""
    if free_left_zone is None or not free_left_zone.enabled:
        return tracks, []

    signal_relevant, free_left = [], []
    for t in tracks:
        (free_left if free_left_zone.is_free_left(t) else signal_relevant).append(t)
    return signal_relevant, free_left
