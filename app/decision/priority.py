"""
Priority scoring - the core formula the autonomous scheduler ranks lanes by.

    Priority = w_count * vehicle_count
             + w_wait  * waiting_time_s
             + w_queue * queue_length_m
             + emergency_bonus (if an emergency vehicle is present)

All weights and the emergency bonus are configurable in `core/config.py`. This
function is pure (no side effects, no I/O) precisely so it's trivial to unit
test and trivial to later replace with `policy.predict(observation)` from a
trained RL agent - see `decision/scheduler.py` for the swap point.
"""
from __future__ import annotations

from app.core.config import settings
from app.core.models import LaneState


def compute_priority(lane_state: LaneState) -> float:
    score = (
        settings.weight_vehicle_count * lane_state.vehicle_count_in_frame
        + settings.weight_waiting_time * lane_state.waiting_time_s
        + settings.weight_queue_length * lane_state.queue_length_m
    )

    if lane_state.has_emergency:
        score += settings.emergency_bonus

    if lane_state.waiting_time_s > settings.max_wait_seconds:
        score += settings.starvation_priority_boost

    return round(score, 2)


def compute_green_duration_s(vehicle_count: int) -> int:
    """Dynamic green time: a floor plus a linear term in queued vehicle count,
    clamped to [min_green_seconds, max_green_seconds]."""
    raw = settings.min_green_seconds + vehicle_count * settings.seconds_per_vehicle
    return int(max(settings.min_green_seconds, min(settings.max_green_seconds, raw)))
