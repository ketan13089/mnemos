"""
Object detection using Ultralytics YOLO11n.

Detects people, vehicles, electronics, furniture, animals, and everyday objects
in video frames. Returns bounding boxes, confidence scores, and class labels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from app.config import DeviceType, Settings

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single object detection result."""
    class_name: str
    class_id: int
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2] pixel coordinates
    timestamp: float = 0.0


@dataclass
class DetectionResult:
    """Object detection results for a single frame."""
    detections: list[Detection]
    timestamp: float
    frame_index: int

    @property
    def object_names(self) -> list[str]:
        """Unique detected object class names."""
        return list(set(d.class_name for d in self.detections))

    @property
    def object_counts(self) -> dict[str, int]:
        """Count of each detected object class."""
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts


class ObjectDetector:
    """
    YOLO11n object detection engine.

    Optimized for RTX 3050 4GB:
      - YOLO11n is ~6MB, very lightweight on GPU
      - Supports batch inference for efficiency
      - Configurable confidence and IoU thresholds
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._model_path = settings.yolo.model
        self._confidence = settings.yolo.confidence_threshold
        self._iou = settings.yolo.iou_threshold
        self._max_det = settings.yolo.max_detections
        self._classes = settings.yolo.classes

        # YOLO is small enough to always stay on GPU
        if settings.yolo.device == DeviceType.AUTO:
            import torch
            self._device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = "0" if settings.yolo.device == DeviceType.CUDA else "cpu"

    def _ensure_model(self) -> None:
        """Lazy-load YOLO model."""
        if self._model is not None:
            return

        from ultralytics import YOLO

        logger.info(
            "Loading YOLO model",
            extra={"model": self._model_path, "device": self._device},
        )

        self._model = YOLO(self._model_path)
        logger.info("YOLO model loaded")

    def detect(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
        frame_index: int = 0,
    ) -> DetectionResult:
        """
        Detect objects in a single frame.

        Args:
            frame: BGR image (OpenCV format).
            timestamp: Frame timestamp in seconds.
            frame_index: Frame index.

        Returns:
            DetectionResult with all detections.
        """
        self._ensure_model()
        assert self._model is not None

        results = self._model(
            frame,
            conf=self._confidence,
            iou=self._iou,
            max_det=self._max_det,
            classes=self._classes,
            device=self._device,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                cls_name = result.names[cls_id]
                conf = float(boxes.conf[i].item())
                bbox = boxes.xyxy[i].tolist()

                detections.append(Detection(
                    class_name=cls_name,
                    class_id=cls_id,
                    confidence=conf,
                    bbox=bbox,
                    timestamp=timestamp,
                ))

        return DetectionResult(
            detections=detections,
            timestamp=timestamp,
            frame_index=frame_index,
        )

    def detect_batch(
        self,
        frames: list[np.ndarray],
        timestamps: list[float],
    ) -> list[DetectionResult]:
        """
        Detect objects in a batch of frames.

        Args:
            frames: List of BGR images.
            timestamps: Corresponding timestamps.

        Returns:
            List of DetectionResult for each frame.
        """
        self._ensure_model()
        assert self._model is not None

        results = self._model(
            frames,
            conf=self._confidence,
            iou=self._iou,
            max_det=self._max_det,
            classes=self._classes,
            device=self._device,
            verbose=False,
        )

        detection_results: list[DetectionResult] = []
        for idx, result in enumerate(results):
            detections: list[Detection] = []
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    cls_name = result.names[cls_id]
                    conf = float(boxes.conf[i].item())
                    bbox = boxes.xyxy[i].tolist()

                    detections.append(Detection(
                        class_name=cls_name,
                        class_id=cls_id,
                        confidence=conf,
                        bbox=bbox,
                        timestamp=timestamps[idx],
                    ))

            detection_results.append(DetectionResult(
                detections=detections,
                timestamp=timestamps[idx],
                frame_index=idx,
            ))

        return detection_results

    def unload_model(self) -> None:
        """Unload model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("YOLO model unloaded")
