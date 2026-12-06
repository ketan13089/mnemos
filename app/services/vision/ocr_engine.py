"""
OCR engine with adapter pattern supporting EasyOCR and PaddleOCR.

Extracts readable text from video frames (slides, whiteboards, signs, screens).
EasyOCR is default (simpler Windows install); PaddleOCR optional for higher accuracy.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from app.config import OCREngine, Settings

logger = logging.getLogger(__name__)


@dataclass
class OCRDetection:
    """A single OCR text detection."""
    text: str
    confidence: float
    bbox: list[list[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    timestamp: float = 0.0


@dataclass
class OCRResult:
    """OCR results for a single frame."""
    detections: list[OCRDetection]
    timestamp: float
    frame_index: int

    @property
    def all_text(self) -> str:
        """All detected text joined as a single string."""
        return " ".join(d.text for d in self.detections if d.text.strip())

    @property
    def text_list(self) -> list[str]:
        """List of all detected text strings."""
        return [d.text for d in self.detections if d.text.strip()]


class OCREngineBase(ABC):
    """Abstract base class for OCR engines."""

    @abstractmethod
    def detect_text(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
        frame_index: int = 0,
    ) -> OCRResult:
        """Detect text in a single frame."""
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Free GPU memory used by the engine."""
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Free GPU memory used by the engine."""
        ...


class EasyOCRAdapter(OCREngineBase):
    """EasyOCR adapter — simple installation, good general-purpose OCR."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._reader = None
        self._languages = settings.ocr.languages
        self._confidence_threshold = settings.ocr.confidence_threshold
        self._gpu = settings.ocr.gpu
        self._detail = settings.ocr.easyocr.detail
        self._paragraph = settings.ocr.easyocr.paragraph

    def _ensure_model(self) -> None:
        """Lazy-load EasyOCR reader."""
        if self._reader is not None:
            return

        import easyocr

        logger.info(
            "Loading EasyOCR",
            extra={"languages": self._languages, "gpu": self._gpu},
        )
        self._reader = easyocr.Reader(
            self._languages,
            gpu=self._gpu,
            verbose=False,
        )
        logger.info("EasyOCR loaded")

    def detect_text(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
        frame_index: int = 0,
    ) -> OCRResult:
        """Detect text using EasyOCR."""
        self._ensure_model()
        assert self._reader is not None

        # EasyOCR expects RGB
        import cv2
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        logger.debug(f"Detecting text in frame {frame_index}...")
        raw_results = self._reader.readtext(
            rgb_frame,
            detail=self._detail,
            paragraph=self._paragraph,
            batch_size=1,
            workers=0,
            canvas_size=1280,
        )

        detections: list[OCRDetection] = []
        for result in raw_results:
            if self._detail:
                if len(result) == 3:
                    bbox, text, confidence = result
                else:
                    bbox, text = result
                    confidence = 1.0
                if confidence >= self._confidence_threshold and text.strip():
                    detections.append(OCRDetection(
                        text=text.strip(),
                        confidence=confidence,
                        bbox=[[float(x) for x in point] for point in bbox],
                        timestamp=timestamp,
                    ))
            else:
                text = result
                if text.strip():
                    detections.append(OCRDetection(
                        text=text.strip(),
                        confidence=1.0,
                        bbox=[],
                        timestamp=timestamp,
                    ))

        return OCRResult(
            detections=detections,
            timestamp=timestamp,
            frame_index=frame_index,
        )

    def unload_model(self) -> None:
        """Free EasyOCR from memory."""
        if self._reader is not None:
            logger.info("Unloading EasyOCR to free VRAM")
            del self._reader
            self._reader = None

            import gc

            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()


class PaddleOCRAdapter(OCREngineBase):
    """PaddleOCR adapter — higher accuracy, more complex installation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ocr = None
        self._confidence_threshold = settings.ocr.confidence_threshold
        self._lang = settings.ocr.paddleocr.lang
        self._use_angle_cls = settings.ocr.paddleocr.use_angle_cls
        self._gpu = settings.ocr.gpu

    def _ensure_model(self) -> None:
        """Lazy-load PaddleOCR."""
        if self._ocr is not None:
            return

        try:
            from paddleocr import PaddleOCR

            logger.info("Loading PaddleOCR", extra={"lang": self._lang})
            self._ocr = PaddleOCR(lang=self._lang)
            logger.info("PaddleOCR loaded")
        except ImportError:
            raise ImportError(
                "PaddleOCR not installed. Install with: pip install paddlepaddle paddleocr"
            )

    def detect_text(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0,
        frame_index: int = 0,
    ) -> OCRResult:
        """Detect text using PaddleOCR."""
        self._ensure_model()
        assert self._ocr is not None

        raw_results = self._ocr.ocr(frame, cls=self._use_angle_cls)

        detections: list[OCRDetection] = []
        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                bbox = line[0]
                text = line[1][0]
                confidence = line[1][1]

                if confidence >= self._confidence_threshold and text.strip():
                    detections.append(OCRDetection(
                        text=text.strip(),
                        confidence=confidence,
                        bbox=bbox,
                        timestamp=timestamp,
                    ))

        return OCRResult(
            detections=detections,
            timestamp=timestamp,
            frame_index=frame_index,
        )

    def unload_model(self) -> None:
        """Free PaddleOCR from memory."""
        if self._ocr is not None:
            logger.info("Unloading PaddleOCR to free VRAM")
            del self._ocr
            self._ocr = None

            import gc

            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()


def create_ocr_engine(settings: Settings) -> OCREngineBase:
    """Factory function to create the configured OCR engine."""
    if settings.ocr.engine == OCREngine.PADDLEOCR:
        logger.info("Using PaddleOCR engine")
        return PaddleOCRAdapter(settings)
    else:
        logger.info("Using EasyOCR engine")
        return EasyOCRAdapter(settings)
