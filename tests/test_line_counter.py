import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.models import TrackedObject
from app.counting.line_counter import LaneCounter


def _box(track_id, cy, cls_name="car"):
    return TrackedObject(track_id=track_id, cls_name=cls_name, confidence=0.9, x1=10, y1=cy - 5, x2=30, y2=cy + 5)


def test_vehicle_counted_once_on_crossing():
    counter = LaneCounter(lane="north", frame_width=960, frame_height=540, axis="horizontal", line_position=0.5)
    line_y = 0.5 * 540  # = 270

    # Approaching from above the line, then crossing it.
    counter.update([_box(1, line_y - 50)])
    counter.update([_box(1, line_y - 10)])
    crossed_now = counter.update([_box(1, line_y + 10)])

    assert crossed_now == 1
    assert counter.cumulative_count == 1


def test_vehicle_not_double_counted_after_crossing():
    counter = LaneCounter(lane="north", frame_width=960, frame_height=540, axis="horizontal", line_position=0.5)
    line_y = 270

    counter.update([_box(1, line_y - 10)])
    counter.update([_box(1, line_y + 10)])  # crosses here
    counter.update([_box(1, line_y + 30)])  # still past the line, same track
    counter.update([_box(1, line_y + 60)])

    assert counter.cumulative_count == 1


def test_multiple_distinct_vehicles_counted_separately():
    counter = LaneCounter(lane="east", frame_width=960, frame_height=540, axis="vertical", line_position=0.5)
    line_x = 480

    counter.update([_box(1, 0), _box(2, 0)])  # reuse _box helper loosely; only track_id/crossing matters here
    # Manually craft vertical crossings for two distinct IDs.
    from app.core.models import TrackedObject as T

    def vbox(tid, cx):
        return T(track_id=tid, cls_name="car", confidence=0.9, x1=cx - 5, y1=10, x2=cx + 5, y2=30)

    counter.update([vbox(10, line_x - 50), vbox(11, line_x - 60)])
    crossed = counter.update([vbox(10, line_x + 10), vbox(11, line_x + 10)])

    assert crossed == 2
    assert counter.cumulative_count == 2
    assert counter.counts_by_class.get("car") == 2
