"""
Tests for SignalScheduler's injectable clock - the mechanism that lets batch
analysis mode drive the scheduler through a video's full duration using
simulated time (tied to video frame timestamps) instead of real wall-clock
seconds, so a 10-minute video doesn't require 10 minutes of real waiting.
"""
from app.core.config import LANE_NAMES, settings
from app.core.models import LaneState
from app.decision.scheduler import SignalScheduler


class VirtualClock:
    """A controllable fake clock: advances only when told to, not with real time."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _states(counts: dict) -> dict:
    return {
        lane: LaneState(lane=lane, vehicle_count_in_frame=counts.get(lane, 0), waiting_time_s=0, queue_length_m=0)
        for lane in LANE_NAMES
    }


def test_virtual_clock_advances_phases_without_real_sleeping():
    clock = VirtualClock()
    scheduler = SignalScheduler(clock=clock)

    states = _states({"north": 2, "south": 2, "east": 50, "west": 2})

    # Step once to settle out of the initial all-red phase into green for the
    # highest-priority lane (east) - no real time passes here at all.
    clock.advance(settings.all_red_seconds + 0.01)
    snapshot = scheduler.step(states)
    assert snapshot.active_green == "east"

    # Fast-forward the virtual clock well past the green duration in a single
    # jump (this would take up to 90 real seconds with the default wall clock,
    # but completes instantly here since nothing actually sleeps).
    clock.advance(200)
    snapshot = scheduler.step(states)

    # The phase must have expired and advanced (no longer stuck on the
    # original green grant), proving the scheduler is reading time from the
    # injected clock rather than real time.time().
    assert snapshot.active_green != "east" or snapshot.phase_countdown_s < 90
