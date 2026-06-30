"""
Regression test for a wiring bug: LanePipeline.apply_signal() correctly ticked
the internal WaitTimeTracker, but the resulting waiting_time_s never made it
into the published LaneState - _process_tracks() was copying the *previous*
LaneState's waiting_time_s instead of reading the live tracker, and
apply_signal() never wrote its result back into _latest_state at all. The
result was waiting_time_s staying at 0.0 forever in the API/dashboard even
while lanes sat at red for minutes, which silently broke both the dashboard's
"Waiting" stat and the priority formula's wait-time term and starvation
prevention (both depend on waiting_time_s being real).
"""
import time

from app.core.models import SignalColor
from app.core.lane_pipeline import LanePipeline


def test_apply_signal_updates_published_waiting_time_immediately():
    pipeline = LanePipeline(lane="north", source="videos/north.mp4", shared_model=None)

    # Initially red with no elapsed time tracked yet.
    pipeline.apply_signal(SignalColor.RED)
    first_wait = pipeline.get_state().waiting_time_s
    assert first_wait >= 0.0

    time.sleep(0.2)
    pipeline.apply_signal(SignalColor.RED)
    second_wait = pipeline.get_state().waiting_time_s

    # Waiting time must have increased while red, and that increase must be
    # visible via get_state() without needing a video frame to be processed.
    assert second_wait > first_wait


def test_waiting_time_resets_to_zero_on_green_and_is_published():
    pipeline = LanePipeline(lane="south", source="videos/south.mp4", shared_model=None)

    pipeline.apply_signal(SignalColor.RED)
    time.sleep(0.2)
    pipeline.apply_signal(SignalColor.RED)
    assert pipeline.get_state().waiting_time_s > 0.0

    pipeline.apply_signal(SignalColor.GREEN)
    assert pipeline.get_state().waiting_time_s == 0.0
