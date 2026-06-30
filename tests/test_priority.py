import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.models import LaneState
from app.decision.priority import compute_green_duration_s, compute_priority


def test_priority_matches_weighted_formula():
    state = LaneState(lane="north", vehicle_count_in_frame=30, waiting_time_s=60, queue_length_m=45)
    expected = 0.5 * 30 + 0.3 * 60 + 0.2 * 45
    assert compute_priority(state) == round(expected, 2)


def test_emergency_bonus_dominates():
    busy = LaneState(lane="east", vehicle_count_in_frame=50, waiting_time_s=170, queue_length_m=80)
    emergency = LaneState(lane="west", vehicle_count_in_frame=1, waiting_time_s=1, queue_length_m=1, has_emergency=True)
    assert compute_priority(emergency) > compute_priority(busy)


def test_starvation_boost_applies_above_threshold():
    just_under = LaneState(lane="north", vehicle_count_in_frame=1, waiting_time_s=179, queue_length_m=1)
    just_over = LaneState(lane="north", vehicle_count_in_frame=1, waiting_time_s=181, queue_length_m=1)
    assert compute_priority(just_over) - compute_priority(just_under) > 100


def test_green_duration_respects_min_and_max_clamp():
    assert compute_green_duration_s(0) == 15
    assert compute_green_duration_s(5) == 25
    assert compute_green_duration_s(1000) == 90
