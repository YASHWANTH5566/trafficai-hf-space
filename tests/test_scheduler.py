import time

from app.core.config import LANE_NAMES, settings
from app.core.models import LaneState
from app.decision.scheduler import SignalScheduler


def _states(counts: dict, emergency_lane: str | None = None) -> dict:
    return {
        lane: LaneState(
            lane=lane,
            vehicle_count_in_frame=counts.get(lane, 0),
            waiting_time_s=0,
            queue_length_m=0,
            has_emergency=(lane == emergency_lane),
        )
        for lane in LANE_NAMES
    }


def test_highest_priority_lane_gets_green(monkeypatch):
    monkeypatch.setattr(settings, "all_red_seconds", 0.01)
    monkeypatch.setattr(settings, "yellow_seconds", 0.01)
    scheduler = SignalScheduler()

    states = _states({"north": 2, "south": 2, "east": 50, "west": 2})
    snapshot = None
    for _ in range(5):
        snapshot = scheduler.step(states)
        time.sleep(0.02)

    assert snapshot is not None
    assert snapshot.active_green == "east"
    assert snapshot.lanes["east"].signal.value == "green"


def test_emergency_forces_override_and_holds_other_lanes_red(monkeypatch):
    monkeypatch.setattr(settings, "all_red_seconds", 0.01)
    monkeypatch.setattr(settings, "yellow_seconds", 0.01)
    scheduler = SignalScheduler()

    # Settle into normal scheduling first.
    states = _states({"north": 2, "south": 2, "east": 50, "west": 2})
    for _ in range(3):
        scheduler.step(states)
        time.sleep(0.02)

    # Now inject an emergency vehicle on a different lane.
    states = _states({"north": 2, "south": 2, "east": 50, "west": 1}, emergency_lane="west")
    snapshot = None
    for _ in range(5):
        snapshot = scheduler.step(states)
        time.sleep(0.02)

    assert snapshot is not None
    assert snapshot.system_mode == "EMERGENCY_OVERRIDE"
    assert snapshot.lanes["west"].signal.value == "green"
    for lane in ("north", "south", "east"):
        assert snapshot.lanes[lane].signal.value == "red"


def test_total_vehicles_processed_sums_cumulative_counts():
    scheduler = SignalScheduler()
    states = _states({"north": 0, "south": 0, "east": 0, "west": 0})
    for lane in LANE_NAMES:
        states[lane].cumulative_count = 7
    snapshot = scheduler.step(states)
    assert snapshot.total_vehicles_processed == 7 * len(LANE_NAMES)
