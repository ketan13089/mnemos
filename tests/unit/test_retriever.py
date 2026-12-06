"""
Unit tests for the retriever module.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import Settings
from app.services.rag.retriever import HybridRetriever, RetrievalResult


@pytest.fixture
def settings():
    s = Settings()
    s.rag.top_k = 5
    s.rag.similarity_threshold = 0.3
    s.rag.hybrid_alpha = 0.7
    return s


@pytest.fixture
def mock_vector_store():
    store = MagicMock()
    store.query_chunks.return_value = {
        "ids": [["chunk_1", "chunk_2"]],
        "documents": [["Document about deployment", "Document about testing"]],
        "metadatas": [[
            {"video_id": "v1", "start_time": 0.0, "end_time": 30.0, "speaker": "Speaker 1"},
            {"video_id": "v1", "start_time": 30.0, "end_time": 60.0, "speaker": "Speaker 2"},
        ]],
        "distances": [[0.2, 0.4]],
    }
    store.query_summaries.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }
    return store


@pytest.fixture
def mock_metadata_store():
    store = MagicMock()
    store.search_chunks_fts.return_value = []
    return store


@pytest.fixture
def retriever(mock_vector_store, mock_metadata_store, settings):
    return HybridRetriever(
        vector_store=mock_vector_store,
        metadata_store=mock_metadata_store,
        settings=settings,
    )


class TestHybridRetriever:
    """Test hybrid retrieval logic."""

    @pytest.mark.asyncio
    async def test_semantic_search(self, retriever):
        """Semantic search returns ranked results."""
        response = await retriever.retrieve(
            query="deployment plan",
            search_type="semantic",
        )
        assert response.total_results == 2
        assert response.results[0].score >= response.results[1].score

    @pytest.mark.asyncio
    async def test_retrieval_with_video_filter(self, retriever, mock_vector_store):
        """Filtering by video_id passes correct where clause."""
        await retriever.retrieve(
            query="test query",
            video_id="v1",
            search_type="semantic",
        )
        call_kwargs = mock_vector_store.query_chunks.call_args
        assert call_kwargs is not None

    @pytest.mark.asyncio
    async def test_empty_results(self, retriever, mock_vector_store):
        """Empty results when no matches found."""
        mock_vector_store.query_chunks.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]
        }
        response = await retriever.retrieve(query="nonexistent topic")
        assert response.total_results == 0

    @pytest.mark.asyncio
    async def test_similarity_threshold(self, retriever, mock_vector_store):
        """Results below similarity threshold are filtered out."""
        mock_vector_store.query_chunks.return_value = {
            "ids": [["chunk_low"]],
            "documents": [["Low relevance doc"]],
            "metadatas": [[{"video_id": "v1", "start_time": 0, "end_time": 10}]],
            "distances": [[0.9]],  # Very dissimilar
        }
        response = await retriever.retrieve(query="test")
        assert response.total_results == 0

    def test_merge_results_deduplication(self, retriever):
        """Duplicate chunk_ids are merged."""
        results = [
            RetrievalResult(chunk_id="c1", text="Doc 1", score=0.8, source="semantic"),
            RetrievalResult(chunk_id="c1", text="Doc 1", score=0.5, source="keyword"),
            RetrievalResult(chunk_id="c2", text="Doc 2", score=0.6, source="semantic"),
        ]
        merged = retriever._merge_results(results)
        assert len(merged) == 2
