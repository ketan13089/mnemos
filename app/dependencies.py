"""
Dependency injection container for MNEMOS.

Provides lazy-loaded, cached singletons for all services.
Models are loaded on first access and GPU/CPU allocation is managed
based on RTX 3050 4GB VRAM constraints (sequential loading).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from app.services.audio.transcriber import Transcriber
    from app.services.fusion.chunk_builder import ChunkBuilder
    from app.services.fusion.event_builder import EventBuilder
    from app.services.ingestion.video_ingestor import VideoIngestor
    from app.services.llm.ollama_client import OllamaClient
    from app.services.rag.embedder import TextEmbedder
    from app.services.rag.memory import MemoryManager
    from app.services.rag.retriever import HybridRetriever
    from app.services.rag.summarizer import Summarizer
    from app.services.vision.image_embedder import ImageEmbedder
    from app.services.vision.object_detector import ObjectDetector
    from app.services.vision.ocr_engine import OCREngineBase
    from app.services.vision.scene_captioner import SceneCaptioner
    from app.storage.metadata_store import MetadataStore
    from app.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_metadata_store() -> "MetadataStore":
    """Get cached MetadataStore singleton."""
    from app.storage.metadata_store import MetadataStore
    return MetadataStore(get_settings())


@lru_cache(maxsize=1)
def get_vector_store() -> "VectorStore":
    """Get cached VectorStore singleton."""
    from app.storage.vector_store import VectorStore
    return VectorStore(get_settings())


@lru_cache(maxsize=1)
def get_video_ingestor() -> "VideoIngestor":
    """Get cached VideoIngestor singleton."""
    from app.services.ingestion.video_ingestor import VideoIngestor
    return VideoIngestor(get_settings())


@lru_cache(maxsize=1)
def get_transcriber() -> "Transcriber":
    """Get cached Transcriber singleton."""
    from app.services.audio.transcriber import Transcriber
    return Transcriber(get_settings())


@lru_cache(maxsize=1)
def get_object_detector() -> "ObjectDetector":
    """Get cached ObjectDetector singleton."""
    from app.services.vision.object_detector import ObjectDetector
    return ObjectDetector(get_settings())


@lru_cache(maxsize=1)
def get_ocr_engine() -> "OCREngineBase":
    """Get cached OCR engine singleton."""
    from app.services.vision.ocr_engine import create_ocr_engine
    return create_ocr_engine(get_settings())


@lru_cache(maxsize=1)
def get_scene_captioner() -> "SceneCaptioner":
    """Get cached SceneCaptioner singleton."""
    from app.services.vision.scene_captioner import SceneCaptioner
    return SceneCaptioner(get_settings())


@lru_cache(maxsize=1)
def get_image_embedder() -> "ImageEmbedder":
    """Get cached ImageEmbedder singleton."""
    from app.services.vision.image_embedder import ImageEmbedder
    return ImageEmbedder(get_settings())


@lru_cache(maxsize=1)
def get_text_embedder() -> "TextEmbedder":
    """Get cached TextEmbedder singleton."""
    from app.services.rag.embedder import TextEmbedder
    return TextEmbedder(get_settings())


@lru_cache(maxsize=1)
def get_ollama_client() -> "OllamaClient":
    """Get cached OllamaClient singleton."""
    from app.services.llm.ollama_client import OllamaClient
    return OllamaClient(get_settings())


@lru_cache(maxsize=1)
def get_event_builder() -> "EventBuilder":
    """Get cached EventBuilder singleton."""
    from app.services.fusion.event_builder import EventBuilder
    return EventBuilder()


@lru_cache(maxsize=1)
def get_chunk_builder() -> "ChunkBuilder":
    """Get cached ChunkBuilder singleton."""
    from app.services.fusion.chunk_builder import ChunkBuilder
    return ChunkBuilder(get_settings())


@lru_cache(maxsize=1)
def get_summarizer() -> "Summarizer":
    """Get cached Summarizer singleton."""
    from app.services.rag.summarizer import Summarizer
    return Summarizer(get_ollama_client())


@lru_cache(maxsize=1)
def get_retriever() -> "HybridRetriever":
    """Get cached HybridRetriever singleton."""
    from app.services.rag.retriever import HybridRetriever
    return HybridRetriever(
        vector_store=get_vector_store(),
        metadata_store=get_metadata_store(),
        settings=get_settings(),
    )


@lru_cache(maxsize=1)
def get_memory_manager() -> "MemoryManager":
    """Get cached MemoryManager singleton."""
    from app.services.rag.memory import MemoryManager
    return MemoryManager(
        metadata_store=get_metadata_store(),
        vector_store=get_vector_store(),
        summarizer=get_summarizer(),
        settings=get_settings(),
    )
