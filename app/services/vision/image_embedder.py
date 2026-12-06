"""
CLIP image embedding for visual similarity search.

Generates embeddings for video frames that can be searched using text queries.
Runs on CPU by default to save VRAM for heavier models.
"""

from __future__ import annotations

import logging

import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)


class ImageEmbedder:
    """
    CLIP-based image embedder for visual similarity search.

    Generates frame embeddings and text embeddings in the same space,
    enabling text-to-image search (e.g., "find frames with a whiteboard").

    Runs on CPU by default to conserve GPU VRAM for YOLO/Florence-2.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._model_name = settings.clip.model
        self._pretrained = settings.clip.pretrained
        self._device = settings.clip.device
        self._batch_size = settings.clip.batch_size

    def _ensure_model(self) -> None:
        """Lazy-load CLIP model."""
        if self._model is not None:
            return

        import open_clip

        logger.info(
            "Loading CLIP model",
            extra={"model": self._model_name, "pretrained": self._pretrained, "device": self._device},
        )

        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            self._model_name,
            pretrained=self._pretrained,
            device=self._device,
        )
        self._tokenizer = open_clip.get_tokenizer(self._model_name)

        self._model.eval()
        logger.info("CLIP model loaded")

    def embed_frame(self, frame: np.ndarray) -> list[float]:
        """
        Generate a CLIP embedding for a single frame.

        Args:
            frame: BGR image (OpenCV format).

        Returns:
            Normalized embedding vector as list of floats.
        """
        self._ensure_model()
        assert self._model is not None and self._preprocess is not None

        import cv2
        import torch
        from PIL import Image

        # Convert BGR to RGB PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        # Preprocess and embed
        image_tensor = self._preprocess(image).unsqueeze(0).to(self._device)

        with torch.no_grad():
            features = self._model.encode_image(image_tensor)
            features /= features.norm(dim=-1, keepdim=True)

        return features.squeeze().cpu().tolist()

    def embed_frames_batch(self, frames: list[np.ndarray]) -> list[list[float]]:
        """
        Generate CLIP embeddings for a batch of frames.

        Args:
            frames: List of BGR images.

        Returns:
            List of embedding vectors.
        """
        self._ensure_model()
        assert self._model is not None and self._preprocess is not None

        import cv2
        import torch
        from PIL import Image

        embeddings: list[list[float]] = []

        for i in range(0, len(frames), self._batch_size):
            batch = frames[i:i + self._batch_size]
            images = []
            for frame in batch:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                images.append(self._preprocess(pil_img))

            image_tensor = torch.stack(images).to(self._device)

            with torch.no_grad():
                features = self._model.encode_image(image_tensor)
                features /= features.norm(dim=-1, keepdim=True)

            embeddings.extend(features.cpu().tolist())

        logger.info("Batch image embedding complete", extra={"count": len(embeddings)})
        return embeddings

    def embed_text(self, text: str) -> list[float]:
        """
        Generate a CLIP text embedding for text-to-image search.

        Args:
            text: Query text (e.g., "a whiteboard with diagrams").

        Returns:
            Normalized embedding vector.
        """
        self._ensure_model()
        assert self._model is not None and self._tokenizer is not None

        import torch

        tokens = self._tokenizer([text]).to(self._device)

        with torch.no_grad():
            features = self._model.encode_text(tokens)
            features /= features.norm(dim=-1, keepdim=True)

        return features.squeeze().cpu().tolist()

    def unload_model(self) -> None:
        """Unload model to free memory."""
        if self._model is not None:
            del self._model
            del self._preprocess
            del self._tokenizer
            self._model = None
            self._preprocess = None
            self._tokenizer = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("CLIP model unloaded")
