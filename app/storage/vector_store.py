"""
ChromaDB vector store wrapper.

Manages three collections:
  - chunks: BGE embeddings of chunk text
  - summaries: BGE embeddings of hierarchical summaries
  - frames: CLIP embeddings of keyframes
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from app.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    ChromaDB vector store managing multiple collections for multimodal RAG.

    Uses PersistentClient for local storage. Embedding functions are
    injected per-collection to match the embedding model used.
    """

    def __init__(self, settings: Settings) -> None:
        persist_dir = Path(settings.chroma.persist_directory)
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._settings = settings
        self._prefix = settings.chroma.collection_prefix
        self._distance_fn = settings.chroma.distance_function

        # Initialize persistent client
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        # BGE embedding function for text collections
        self._bge_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embeddings.model,
            device=settings.embeddings.device,
        )

        # Initialize collections
        self._chunks_collection = self._client.get_or_create_collection(
            name=f"{self._prefix}_chunks",
            embedding_function=self._bge_ef,
            metadata={"hnsw:space": self._distance_fn},
        )
        self._summaries_collection = self._client.get_or_create_collection(
            name=f"{self._prefix}_summaries",
            embedding_function=self._bge_ef,
            metadata={"hnsw:space": self._distance_fn},
        )
        # Frames collection uses pre-computed CLIP embeddings (no auto-embedding)
        self._frames_collection = self._client.get_or_create_collection(
            name=f"{self._prefix}_frames",
            metadata={"hnsw:space": self._distance_fn},
        )

        logger.info(
            "VectorStore initialized",
            extra={
                "persist_dir": str(persist_dir),
                "chunks_count": self._chunks_collection.count(),
                "summaries_count": self._summaries_collection.count(),
                "frames_count": self._frames_collection.count(),
            },
        )

    # -----------------------------------------------------------------------
    # Chunks Collection
    # -----------------------------------------------------------------------

    def add_chunk(
        self,
        chunk_id: str,
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        """
        Add a chunk to the vector store. Text is auto-embedded by BGE.

        Args:
            chunk_id: Unique chunk identifier.
            text: Combined text (transcript + caption + OCR + summary).
            metadata: Filterable metadata (video_id, start_time, end_time, etc).
        """
        # ChromaDB metadata values must be str, int, float, or bool
        clean_meta = self._clean_metadata(metadata)

        self._chunks_collection.upsert(
            ids=[chunk_id],
            documents=[text],
            metadatas=[clean_meta],
        )

    def add_chunks_batch(
        self,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Batch-add chunks to the vector store."""
        clean_metas = [self._clean_metadata(m) for m in metadatas]
        self._chunks_collection.upsert(
            ids=chunk_ids,
            documents=texts,
            metadatas=clean_metas,
        )
        logger.info("Batch added chunks", extra={"count": len(chunk_ids)})

    def query_chunks(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
        where_document: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Semantic search on chunks.

        Args:
            query_text: Natural language query.
            n_results: Number of results to return.
            where: Metadata filter (e.g., {"video_id": "..."}).
            where_document: Document content filter.

        Returns:
            ChromaDB query results with ids, documents, metadatas, distances.
        """
        kwargs: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, self._chunks_collection.count() or 1),
        }
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document

        return self._chunks_collection.query(**kwargs)  # type: ignore[no-any-return]

    def get_chunk_count(self) -> int:
        """Get total number of chunks stored."""
        return self._chunks_collection.count()  # type: ignore[no-any-return]

    # -----------------------------------------------------------------------
    # Summaries Collection
    # -----------------------------------------------------------------------

    def add_summary(
        self,
        summary_id: str,
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        """Add a summary embedding to the vector store."""
        clean_meta = self._clean_metadata(metadata)
        self._summaries_collection.upsert(
            ids=[summary_id],
            documents=[text],
            metadatas=[clean_meta],
        )

    def query_summaries(
        self,
        query_text: str,
        n_results: int = 3,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Semantic search on summaries."""
        kwargs: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, self._summaries_collection.count() or 1),
        }
        if where:
            kwargs["where"] = where
        return self._summaries_collection.query(**kwargs)  # type: ignore[no-any-return]

    # -----------------------------------------------------------------------
    # Frames Collection (CLIP embeddings)
    # -----------------------------------------------------------------------

    def add_frame(
        self,
        frame_id: str,
        embedding: list[float],
        metadata: dict[str, Any],
    ) -> None:
        """Add a frame's CLIP embedding to the vector store."""
        clean_meta = self._clean_metadata(metadata)
        self._frames_collection.upsert(
            ids=[frame_id],
            embeddings=[embedding],
            metadatas=[clean_meta],
        )

    def add_frames_batch(
        self,
        frame_ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Batch-add frame embeddings."""
        clean_metas = [self._clean_metadata(m) for m in metadatas]
        self._frames_collection.upsert(
            ids=frame_ids,
            embeddings=embeddings,
            metadatas=clean_metas,
        )

    def query_frames_by_text(
        self,
        text_embedding: list[float],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search frames by CLIP text embedding."""
        kwargs: dict[str, Any] = {
            "query_embeddings": [text_embedding],
            "n_results": min(n_results, self._frames_collection.count() or 1),
        }
        if where:
            kwargs["where"] = where
        return self._frames_collection.query(**kwargs)  # type: ignore[no-any-return]

    # -----------------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------------

    @staticmethod
    def _clean_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        """
        Ensure metadata values are ChromaDB-compatible types.
        Lists and dicts are serialized to comma-separated strings.
        """
        clean: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            elif isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif isinstance(value, list):
                clean[key] = ", ".join(str(v) for v in value)
            elif isinstance(value, dict):
                clean[key] = str(value)
            else:
                clean[key] = str(value)
        return clean

    def reset(self) -> None:
        """Delete all data. Use with caution."""
        self._client.delete_collection(f"{self._prefix}_chunks")
        self._client.delete_collection(f"{self._prefix}_summaries")
        self._client.delete_collection(f"{self._prefix}_frames")
        logger.warning("VectorStore reset — all data deleted")

    def get_stats(self) -> dict[str, int]:
        """Get collection statistics."""
        return {
            "chunks": self._chunks_collection.count(),
            "summaries": self._summaries_collection.count(),
            "frames": self._frames_collection.count(),
        }
