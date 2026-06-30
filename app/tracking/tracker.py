"""
Module 2: Vehicle Tracking.

Wraps Ultralytics' built-in ByteTrack implementation so detections carry a
persistent track ID across frames. This is what lets `counting/` count each
physical vehicle exactly once (on counting-line crossing) instead of once per
frame, since a vehicle visible for 50 frames must contribute 1 to the count,
not 50.

We use Ultralytics' `Boxes.id` (populated when `model.track()` is used with a
ByteTrack/BoT-SORT YAML config) rather than re-implementing ByteTrack from
scratch - this keeps the dependency surface small while still satisfying the
"track IDs persist frame-to-frame" requirement.
"""
from __future__ import annotations

import numpy as np

from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.models import TrackedObject

logger = get_logger(__name__)


class ByteTrackWrapper:
    """Per-lane tracker instance. Each lane needs its own instance because
    Ultralytics keeps tracker state (active tracks, frame counters) attached
    to the model call, keyed by a `persist=True` session that must not be
    shared across independent video streams."""

    def __init__(self, vehicle_classes: tuple[str, ...] | None = None) -> None:
        self.vehicle_classes = set(vehicle_classes or settings.vehicle_classes)
        self._frame_index = 0

    def update(self, model, frame: np.ndarray) -> list[TrackedObject]:
        """Run a tracked-detection pass on one frame using this lane's YOLO model.

        `model` must be a YOLO instance dedicated to this lane/thread, not
        shared with other lanes - `model.track()` mutates the model in place
        on first call (it fuses conv+batchnorm layers), and is not safe to
        call concurrently from multiple threads on the same model object.
        See `VideoEngine.start()` for where each lane gets its own instance.
        `persist=True` plus the `tracker` config keeps this lane's track ID
        space independent across frames.
        """
        self._frame_index += 1
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=settings.confidence_threshold,
            iou=settings.iou_threshold,
            verbose=False,
            device=settings.device,
        )

        tracked: list[TrackedObject] = []
        for result in results:
            names = result.names
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue  # no confirmed tracks yet this frame (e.g. first frame, or all low-conf)
            ids = boxes.id.int().tolist()
            for box, track_id in zip(boxes, ids):
                cls_idx = int(box.cls[0].item())
                cls_name = names.get(cls_idx, str(cls_idx)).strip().lower()
                if cls_name not in self.vehicle_classes:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                tracked.append(
                    TrackedObject(
                        track_id=int(track_id),
                        cls_name=cls_name,
                        confidence=float(box.conf[0].item()),
                        x1=x1, y1=y1, x2=x2, y2=y2,
                    )
                )
        return tracked
