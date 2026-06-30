"""
Top-level orchestrator: owns all four `LanePipeline` instances (each with its
own YOLO model instance - see note below) and the `SignalScheduler`. Runs a
lightweight control-loop thread that periodically pulls each lane's latest
perception state, feeds it to the scheduler, applies the resulting signal
colors back to each lane (so wait timers tick correctly), and publishes the
combined `IntersectionState` for the API/WebSocket layer to read.

This is the one object the FastAPI app depends on; everything else
(detection, tracking, counting, decision) is reachable only through it.
"""
from __future__ import annotations

import threading
import time

from app.core.config import LANE_NAMES, settings
from app.core.lane_pipeline import LanePipeline
from app.core.logging_config import get_logger
from app.core.models import IntersectionState
from app.decision.scheduler import SignalScheduler

logger = get_logger(__name__)


class VideoEngine:
    def __init__(self) -> None:
        self._pipelines: dict[str, LanePipeline] = {}
        self._scheduler = SignalScheduler()
        self._latest_intersection_state: IntersectionState | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._control_thread: threading.Thread | None = None
        self._control_hz = 2.0  # scheduler re-evaluation frequency; independent of per-lane inference FPS

    def start(self) -> None:
        sources = settings.video_sources
        for lane in LANE_NAMES:
            # IMPORTANT: each lane gets its own YOLO model instance, not a
            # shared one. ultralytics' `model.track()` mutates internal model
            # state (it calls `model.fuse()` on first use, which deletes
            # submodules in place) and is not safe to call concurrently from
            # multiple threads on the same model object - sharing one model
            # across the 4 per-lane threads caused a race where the second
            # thread to call `.track()` found the batch-norm layers already
            # removed by the first ("AttributeError: 'Conv' object has no
            # attribute 'bn'"). Separate model instances cost some extra
            # memory (~25MB each for yolov8n) but that's cheap, and since
            # inference is CPU-bound either way, a shared-model-plus-lock
            # design would just serialize all 4 lanes for no throughput gain.
            model = self._load_model_instance(lane)
            pipeline = LanePipeline(lane=lane, source=sources[lane], shared_model=model)
            self._pipelines[lane] = pipeline
            pipeline.start()

        self._control_thread = threading.Thread(target=self._control_loop, name="signal-control", daemon=True)
        self._control_thread.start()
        logger.info("VideoEngine started with lanes=%s", list(self._pipelines))

    def stop(self) -> None:
        self._stop_event.set()
        if self._control_thread is not None:
            self._control_thread.join(timeout=5)
        for pipeline in self._pipelines.values():
            pipeline.stop()

    def get_intersection_state(self) -> IntersectionState | None:
        with self._lock:
            return self._latest_intersection_state

    def get_lane_frame(self, lane: str):
        pipeline = self._pipelines.get(lane)
        return None if pipeline is None else pipeline.get_frame()

    # ---- internal ----

    def _load_model_instance(self, lane: str):
        from ultralytics import YOLO

        logger.info("Loading YOLO model for lane=%s: %s", lane, settings.model_weights)
        model = YOLO(settings.model_weights)
        try:
            model.to(settings.device)
        except Exception:
            logger.warning("Could not move lane=%s model to device=%s", lane, settings.device)
        return model

    def _control_loop(self) -> None:
        interval = 1.0 / self._control_hz
        while not self._stop_event.is_set():
            start = time.time()
            try:
                self._tick()
            except Exception:
                logger.exception("Control loop tick failed")
            elapsed = time.time() - start
            sleep_for = interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _tick(self) -> None:
        lane_states = {lane: p.get_state() for lane, p in self._pipelines.items()}
        intersection_state = self._scheduler.step(lane_states)

        # Feed each lane's resolved signal color back into its pipeline so the
        # wait-time tracker accumulates/resets correctly on the next frame.
        for lane, pipeline in self._pipelines.items():
            pipeline.apply_signal(lane_states[lane].signal)

        with self._lock:
            self._latest_intersection_state = intersection_state


# Module-level singleton; FastAPI's lifespan hook starts/stops it once per process.
engine = VideoEngine()
