"""
Frame deduplication using structural similarity (SSIM).

Skips nearly identical consecutive frames to reduce redundant processing.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from app.config import Settings

logger = logging.getLogger(__name__)


class FrameDeduplicator:
    """
    Detects and skips near-duplicate consecutive frames using SSIM.

    Useful for reducing processing load on static camera feeds,
    paused video, or scenes with minimal movement.
    """

    def __init__(self, settings: Settings) -> None:
        self._threshold = settings.frame.similarity_threshold
        self._prev_gray: np.ndarray | None = None
        self._skip_count = 0

    def is_duplicate(self, frame: np.ndarray) -> bool:
        """
        Check if the frame is a near-duplicate of the previous frame.

        Args:
            frame: BGR image (OpenCV format).

        Returns:
            True if the frame should be skipped (too similar to previous).
        """
        # Convert to grayscale and downscale for faster comparison
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)

        if self._prev_gray is None:
            self._prev_gray = small
            return False

        # Calculate SSIM
        try:
            score = ssim(self._prev_gray, small)
        except Exception:
            self._prev_gray = small
            return False

        self._prev_gray = small

        if score >= self._threshold:
            self._skip_count += 1
            return True

        return False

    def reset(self) -> None:
        """Reset deduplicator state."""
        self._prev_gray = None
        self._skip_count = 0

    @property
    def total_skipped(self) -> int:
        """Total number of frames skipped as duplicates."""
        return self._skip_count
