"""
Module 1: Object Detection.

Thin, swappable wrapper around an Ultralytics YOLO model. Kept deliberately small:
its only job is "frame in, Detection list out". Tracking, counting, and decision
logic live downstream and don't know or care that the detector is YOLOv8 -
swapping in YOLO11 or RT-DETR means changing this file only.
"""
from __future__ import annotations

import numpy as np

from app.core.config import settings
from app.core.logging_config import get_logger
from app.core.models import Detection

logger = get_logger(__name__)


class VehicleDetector:
    """Wraps a YOLO model and filters its raw output down to the vehicle classes
    this system cares about."""

    def __init__(
        self,
        weights_path: str | None = None,
        device: str | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        vehicle_classes: tuple[str, ...] | None = None,
    ) -> None:
        self.weights_path = weights_path or settings.model_weights
        self.device = device or settings.device
        self.confidence_threshold = confidence_threshold if confidence_threshold is not None else settings.confidence_threshold
        self.iou_threshold = iou_threshold if iou_threshold is not None else settings.iou_threshold
        self.vehicle_classes = set(vehicle_classes or settings.vehicle_classes)
        self._model = None  # lazy-loaded; keeps import-time side effects out of module load

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO  # imported lazily so unit tests can mock this module cheaply

        logger.info("Loading YOLO weights from %s on device=%s", self.weights_path, self.device)
        self._model = YOLO(self.weights_path)
        try:
            self._model.to(self.device)
        except Exception:  # pragma: no cover - device unavailable, fall back to default
            logger.warning("Could not move model to device=%s, using model default", self.device)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a single BGR frame and return filtered vehicle detections."""
        if self._model is None:
            self.load()

        results = self._model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
            device=self.device,
        )

        detections: list[Detection] = []
        for result in results:
            names = result.names
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_idx = int(box.cls[0].item())
                cls_name = self._normalize_label(names.get(cls_idx, str(cls_idx)))
                if cls_name not in self.vehicle_classes:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        cls_name=cls_name,
                        confidence=float(box.conf[0].item()),
                        x1=x1, y1=y1, x2=x2, y2=y2,
                    )
                )
        return detections

    @staticmethod
    def _normalize_label(raw_label: str) -> str:
        """Maps a raw model class name to this system's canonical vehicle labels.

        Stock COCO-pretrained YOLOv8 only knows {car, bus, truck, motorcycle,
        bicycle} - it has no concept of ambulance/fire_truck/police_vehicle/
        auto_rickshaw. Production deployments should fine-tune on a dataset that
        includes those classes (see docs/MODEL_TRAINING.md). This mapping keeps
        the rest of the pipeline working with stock weights for development by
        aliasing common synonyms; it has no effect once a fine-tuned model
        already emits the canonical names directly.
        """
        alias_map = {
            "motorbike": "motorcycle",
            "auto": "auto_rickshaw",
            "auto-rickshaw": "auto_rickshaw",
            "tuk-tuk": "auto_rickshaw",
            "ambulance car": "ambulance",
            "fire engine": "fire_truck",
            "firetruck": "fire_truck",
            "police car": "police_vehicle",
            "police": "police_vehicle",
        }
        key = raw_label.strip().lower()
        return alias_map.get(key, key)
