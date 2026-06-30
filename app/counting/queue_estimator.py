"""
Module 4: Queue Length / Density Estimation.

Without lane-segmentation masks (a calibration step every real deployment needs
to do per-camera), we estimate queue length and density from the spatial extent
and count of currently-visible tracked vehicles between the camera and the
counting line, scaled by the configured real-world lane length. This is a
reasonable approximation for a rule-based controller and is intentionally
isolated in its own module so it can be replaced with a proper bird's-eye-view
homography + segmentation approach later without touching anything else.
"""
from __future__ import annotations

from app.core.config import settings
from app.core.models import TrackedObject


def estimate_queue_and_density(
    tracks: list[TrackedObject],
    frame_height: int,
    frame_width: int,
    axis: str,
    line_position: float,
) -> tuple[float, float]:
    """Returns (queue_length_metres, density_pct) for one lane's current frame.

    Approach: of the vehicles currently visible, find the one farthest from the
    counting line (i.e. back of the queue) that is still on the approach side.
    The fraction of the visible lane length occupied gives both queue length
    (in metres, via `lane_visible_length_m`) and density (occupied vehicles *
    average vehicle footprint, as a fraction of the visible lane area).
    """
    if not tracks:
        return 0.0, 0.0

    span = frame_height if axis == "horizontal" else frame_width
    line_px = line_position * span

    # Only vehicles still approaching (haven't crossed yet) count toward the queue.
    approaching_positions = []
    for t in tracks:
        cx, cy = t.centroid
        pos = cy if axis == "horizontal" else cx
        if pos < line_px:  # before the line, i.e. still queued (assumes top/left = approach side)
            approaching_positions.append(pos)

    if not approaching_positions:
        return 0.0, 0.0

    back_of_queue = min(approaching_positions)
    occupied_px = max(0.0, line_px - back_of_queue)
    occupied_fraction = min(1.0, occupied_px / span) if span > 0 else 0.0

    queue_length_m = occupied_fraction * settings.lane_visible_length_m

    # Density: how full the queued segment is, approximated from vehicle count vs.
    # how many average-length vehicles could fit bumper-to-bumper in that segment.
    capacity = max(1.0, queue_length_m / settings.avg_vehicle_length_m)
    density_pct = min(100.0, (len(approaching_positions) / capacity) * 100.0)

    return round(queue_length_m, 1), round(density_pct, 1)
