"""
Per-lane video processing pipeline.

One `LanePipeline` instance owns one video source (file, RTSP stream, or
webcam) and runs detection -> tracking -> counting -> queue/density estimation
-> emergency detection for that lane, frame by frame, in its own background
thread. The `VideoEngine` (see `video_engine.py`) owns four of these (one per
lane) plus the shared `SignalScheduler`, and is the single source of truth the
API layer reads from.

Threading model: each lane reads/decodes/infers on its own thread because
cv2.VideoCapture.read() and YOLO inference are both blocking. A shared
asyncio loop would stall on any one slow frame; threads let four lanes run
independently and the FastAPI app just polls/reads their latest published
state. State publishing uses a simple lock-protected "latest snapshot" rather
than a queue, since the dashboard only ever wants the most recent frame/state,
never a backlog.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from app.core.config import LaneName, settings
from app.core.logging_config import get_logger
from app.core.models import LaneState, TrackedObject
from app.counting.line_counter import DEFAULT_AXIS, LaneCounter
from app.counting.queue_estimator import estimate_queue_and_density
from app.decision.free_left import FreeLeftZone, filter_signal_relevant
from app.decision.wait_tracker import WaitTimeTracker
from app.emergency.emergency_detector import EmergencyDetector
from app.tracking.tracker import ByteTrackWrapper

logger = get_logger(__name__)


class LanePipeline:
    def __init__(self, lane: LaneName, source: str, shared_model) -> None:
        self.lane = lane
        self.source = source
        self._model = shared_model  # this lane's dedicated ultralytics.YOLO instance (NOT shared with other lanes - see VideoEngine.start())
        self._tracker = ByteTrackWrapper()
        self._counter = LaneCounter(
            lane=lane, frame_width=settings.frame_width, frame_height=settings.frame_height
        )
        self._wait_tracker = WaitTimeTracker(lane=lane)
        self._emergency_detector = EmergencyDetector(lane=lane)
        # Disabled by default: enable per-deployment by setting coordinates for
        # this lane's free-left sub-lane (see decision/free_left.py docstring).
        self._free_left_zone = FreeLeftZone(lane=lane, x1=0, y1=0, x2=0, y2=0, enabled=False)

        self._lock = threading.Lock()
        self._latest_state = LaneState(lane=lane)
        self._latest_frame: np.ndarray | None = None  # annotated BGR frame, for MJPEG streaming
        self._frame_times: list[float] = []  # rolling window for FPS calculation

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"lane-{self.lane}", daemon=True)
        self._thread.start()
        logger.info("Started pipeline thread for lane=%s source=%s", self.lane, self.source)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def get_state(self) -> LaneState:
        with self._lock:
            return self._latest_state.model_copy(deep=True)

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def apply_signal(self, signal) -> None:
        """Called by the engine after the scheduler decides this lane's color,
        so the wait tracker can be ticked with ground truth. Writes the
        updated waiting time straight into the published state immediately
        (rather than waiting for the next video frame to publish it), since
        the control loop and the per-frame video loop run independently and
        the wait clock needs to be visible to the API/dashboard in near
        real time, not just whenever the next frame happens to be processed."""
        waiting_time_s = self._wait_tracker.tick(signal)
        with self._lock:
            self._latest_state.signal = signal
            self._latest_state.waiting_time_s = round(waiting_time_s, 1)

    # ---- internal ----

    def _open_capture(self) -> cv2.VideoCapture:
        src = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.frame_height)
        if not cap.isOpened():
            logger.error("Failed to open video source for lane=%s: %s", self.lane, self.source)
        return cap

    def _run(self) -> None:
        cap = self._open_capture()
        target_interval = 1.0 / max(1, settings.target_fps)

        try:
            while not self._stop_event.is_set():
                loop_start = time.time()
                ok, frame = cap.read()
                if not ok:
                    if settings.video_loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    logger.info("Video source exhausted for lane=%s, stopping pipeline", self.lane)
                    break

                frame = cv2.resize(frame, (settings.frame_width, settings.frame_height))

                try:
                    tracks = self._tracker.update(self._model, frame)
                except Exception:
                    logger.exception("Tracking failed for lane=%s; skipping frame", self.lane)
                    tracks = []

                self._process_tracks(frame, tracks)
                self._update_fps()

                elapsed = time.time() - loop_start
                sleep_for = target_interval - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            cap.release()
            logger.info("Released video capture for lane=%s", self.lane)

    def _process_tracks(self, frame: np.ndarray, tracks: list[TrackedObject]) -> None:
        axis = DEFAULT_AXIS.get(self.lane, "horizontal")

        # Free-left vehicles never compete for signal time and are excluded from
        # counting/priority/queue calculations, per the brief's free-left logic.
        signal_relevant, free_left_tracks = filter_signal_relevant(tracks, self._free_left_zone)

        new_crossings = self._counter.update(signal_relevant)

        queue_m, density_pct = estimate_queue_and_density(
            tracks=signal_relevant,
            frame_height=settings.frame_height,
            frame_width=settings.frame_width,
            axis=axis,
            line_position=settings.counting_line_position,
        )

        line_px = settings.counting_line_position * (
            settings.frame_height if axis == "horizontal" else settings.frame_width
        )
        emergency_events = self._emergency_detector.update(signal_relevant, line_px=line_px, axis=axis)
        primary_emergency = self._emergency_detector.primary_event()

        annotated = self._draw_overlays(frame, tracks)  # draw all tracks, including free-left, for visibility

        state = LaneState(
            lane=self.lane,
            vehicle_count_in_frame=len(signal_relevant),
            cumulative_count=self._counter.cumulative_count,
            counts_by_class=self._counter.counts_by_class,
            queue_length_m=queue_m,
            density_pct=density_pct,
            waiting_time_s=self._wait_tracker.waiting_time_s,
            has_emergency=self._emergency_detector.has_active_emergency,
            emergency_class=primary_emergency.cls_name if primary_emergency else None,
            signal=self._latest_state.signal,
            green_remaining_s=self._latest_state.green_remaining_s,
            fps=self._current_fps(),
            tracks=tracks,
        )

        with self._lock:
            self._latest_state = state
            self._latest_frame = annotated

        if new_crossings:
            logger.debug("lane=%s +%d crossings, cumulative=%d", self.lane, new_crossings, state.cumulative_count)

    def _draw_overlays(self, frame: np.ndarray, tracks: list[TrackedObject]) -> np.ndarray:
        annotated = frame.copy()
        axis = DEFAULT_AXIS.get(self.lane, "horizontal")
        (lx1, ly1), (lx2, ly2) = self._counter.line_pixel_coords()
        cv2.line(annotated, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)

        emergency_classes = {"ambulance", "fire_truck", "police_vehicle"}
        for t in tracks:
            color = (0, 0, 255) if t.cls_name in emergency_classes else (60, 200, 60)
            cv2.rectangle(annotated, (int(t.x1), int(t.y1)), (int(t.x2), int(t.y2)), color, 2)
            label = f"{t.cls_name} #{t.track_id}"
            cv2.putText(
                annotated, label, (int(t.x1), max(0, int(t.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
        return annotated

    def _update_fps(self) -> None:
        now = time.time()
        self._frame_times.append(now)
        cutoff = now - 2.0
        self._frame_times = [t for t in self._frame_times if t >= cutoff]

    def _current_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return round((len(self._frame_times) - 1) / span, 1) if span > 0 else 0.0
