"""
Scene change detection using histogram comparison.

Detects significant visual changes between consecutive frames to identify
scene boundaries for event-driven chunking.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)


class SceneDetector:
    """
    Histogram-based scene change detector.

    Compares the color histogram of each frame with the previous frame.
    A large difference indicates a scene change.
    """

    def __init__(self, settings: Settings) -> None:
        self._threshold = settings.frame.scene_change_threshold
        self._prev_hist: np.ndarray | None = None

    def is_scene_change(self, frame: np.ndarray) -> bool:
        """
        Check if the current frame represents a scene change.

        Uses histogram correlation to measure similarity between
        consecutive frames. Returns True if the difference exceeds
        the configured threshold.

        Args:
            frame: BGR image (OpenCV format).

        Returns:
            True if this frame is a scene change boundary.
        """
        # Convert to HSV for more robust histogram comparison
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Calculate histogram on Hue and Saturation channels
        hist = cv2.calcHist(
            [hsv], [0, 1], None, [50, 60], [0, 180, 0, 256]
        )
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

        if self._prev_hist is None:
            self._prev_hist = hist
            return True  # First frame is always a "scene change"

        # Compare histograms using correlation
        # Correlation ranges from -1 (opposite) to 1 (identical)
        correlation = cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL)

        # Low correlation = scene change
        is_change = correlation < (1.0 - self._threshold)
        self._prev_hist = hist

        if is_change:
            logger.debug(
                "Scene change detected",
                extra={"correlation": f"{correlation:.3f}", "threshold": self._threshold},
            )

        return is_change

    def reset(self) -> None:
        """Reset the detector state."""
        self._prev_hist = None
