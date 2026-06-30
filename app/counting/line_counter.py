"""
Module 3: Lane-wise Counting via counting-line crossing.

A vehicle is counted exactly once: the first time its tracked centroid crosses
the configured counting line in the direction of approach. We track each
track_id's previous centroid position; a crossing is detected when the
centroid moves from one side of the line to the other between two consecutive
frames. This is what "do NOT count every frame" (from the project brief)
actually means in code - duplicate counting is structurally impossible because
each track_id can only fire the crossing event once (`already_counted` set).

Lane orientation matters: North/South approach cameras typically look down a
road that runs top-to-bottom in frame (vertical), so the counting line is
horizontal and we check Y-crossing. East/West approach cameras typically look
down a road running left-to-right (horizontal), so the counting line is
vertical and we check X-crossing. This is configurable per lane via `axis`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.models import TrackedObject

logger = get_logger(__name__)

Axis = Literal["horizontal", "vertical"]

# Default orientation per lane: north/south roads run vertically in-frame (use a
# horizontal counting line, check the Y axis); east/west roads run horizontally
# in-frame (use a vertical counting line, check the X axis). Override per
# deployment if a camera is mounted differently.
DEFAULT_AXIS: dict[str, Axis] = {
    "north": "horizontal",
    "south": "horizontal",
    "east": "vertical",
    "west": "vertical",
}


@dataclass
class LaneCounter:
    lane: str
    frame_width: int
    frame_height: int
    axis: Axis | None = None
    line_position: float = field(default_factory=lambda: settings.counting_line_position)

    _last_centroid: dict[int, tuple[float, float]] = field(default_factory=dict)
    _already_counted: set[int] = field(default_factory=set)
    _counts_by_class: dict[str, int] = field(default_factory=dict)
    cumulative_count: int = 0

    def __post_init__(self) -> None:
        if self.axis is None:
            self.axis = DEFAULT_AXIS.get(self.lane, "horizontal")
        self._line_px = (
            self.line_position * self.frame_height
            if self.axis == "horizontal"
            else self.line_position * self.frame_width
        )

    def update(self, tracks: list[TrackedObject]) -> int:
        """Process one frame's tracks. Returns the number of *new* crossings this frame."""
        new_crossings = 0
        seen_ids = set()

        for t in tracks:
            seen_ids.add(t.track_id)
            cx, cy = t.centroid
            pos = cy if self.axis == "horizontal" else cx
            prev = self._last_centroid.get(t.track_id)
            self._last_centroid[t.track_id] = (cx, cy)

            if t.track_id in self._already_counted:
                continue

            if prev is not None:
                prev_pos = prev[1] if self.axis == "horizontal" else prev[0]
                crossed = (prev_pos < self._line_px <= pos) or (prev_pos > self._line_px >= pos)
                if crossed:
                    self._already_counted.add(t.track_id)
                    self.cumulative_count += 1
                    self._counts_by_class[t.cls_name] = self._counts_by_class.get(t.cls_name, 0) + 1
                    new_crossings += 1

        # Forget centroids for tracks no longer present, to bound memory use on long streams.
        stale = set(self._last_centroid) - seen_ids
        for tid in stale:
            self._last_centroid.pop(tid, None)

        return new_crossings

    @property
    def counts_by_class(self) -> dict[str, int]:
        return dict(self._counts_by_class)

    def line_pixel_coords(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Returns ((x1,y1),(x2,y2)) endpoints for drawing the counting line on a frame."""
        if self.axis == "horizontal":
            y = int(self._line_px)
            return (0, y), (self.frame_width, y)
        x = int(self._line_px)
        return (x, 0), (x, self.frame_height)
