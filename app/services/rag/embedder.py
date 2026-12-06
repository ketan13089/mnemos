"""
Text embedding using BAAI/bge-small-en-v1.5 via sentence-transformers.

Generates embeddings for chunk text, summaries, and queries.
Runs on CPU to conserve GPU VRAM for vision models.
"""

from __future__ import annotations

import logging

from app.config import Settings

logger = logging.getLogger(__name__)


class TextEmbedder:
    """
    BGE text embedding engine.

    Generates dense vector embeddings for text content,
    used for semantic search in ChromaDB.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.embeddings.model
        self._device = settings.embeddings.device
        self._batch_size = settings.embeddings.batch_size
        self._normalize = settings.embeddings.normalize
        self._model = None

    def _ensure_model(self) -> None:
        """Lazy-load the embedding model."""
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer

        logger.info(
            "Loading embedding model",
            extra={"model": self._model_name, "device": self._device},
        )

        self._model = SentenceTransformer(
            self._model_name,
            device=self._device,
        )

        logger.info("Embedding model loaded")

    def embed(self, text: str) -> list[float]:
        """
        Generate an embedding for a single text.

        Args:
            text: Input text string.

        Returns:
            Embedding vector as list of floats.
        """
        self._ensure_model()
        assert self._model is not None

        embedding = self._model.encode(
            text,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of input text strings.

        Returns:
            List of embedding vectors.
        """
        self._ensure_model()
        assert self._model is not None

        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def get_embedding_dimension(self) -> int:
        """Get the embedding vector dimension."""
        self._ensure_model()
        assert self._model is not None
        return self._model.get_sentence_embedding_dimension()
