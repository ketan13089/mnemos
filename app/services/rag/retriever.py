"""
Hybrid retrieval engine combining semantic search, metadata filtering,
time filtering, and keyword search.

Implements hierarchical retrieval: search summaries first, then drill
into detailed chunks for more precise results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.storage.metadata_store import MetadataStore
from app.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """A single retrieval result with metadata and relevance score."""
    chunk_id: str
    text: str
    score: float  # Similarity score (higher = more relevant)
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = "semantic"  # semantic, keyword, or hybrid


@dataclass
class RetrievalResponse:
    """Complete retrieval response."""
    results: list[RetrievalResult]
    query: str
    total_results: int
    search_type: str  # semantic, keyword, hybrid

    @property
    def context_text(self) -> str:
        """Combine all result texts into a single context string."""
        return "\n\n".join(r.text for r in self.results if r.text)


class HybridRetriever:
    """
    Hybrid retrieval combining:
      1. Semantic search (ChromaDB vector similarity)
      2. Metadata filtering (speaker, objects, time range)
      3. Keyword search (SQLite FTS5)
      4. Hierarchical retrieval (summaries → chunks)

    Results are ranked by a weighted combination of similarity scores.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        settings: Settings,
    ) -> None:
        self._vector_store = vector_store
        self._metadata_store = metadata_store
        self._top_k = settings.rag.top_k
        self._similarity_threshold = settings.rag.similarity_threshold
        self._hybrid_alpha = settings.rag.hybrid_alpha  # 0=keyword only, 1=semantic only

    async def retrieve(
        self,
        query: str,
        video_id: str | None = None,
        speaker: str | None = None,
        objects: list[str] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        top_k: int | None = None,
        search_type: str = "hybrid",
    ) -> RetrievalResponse:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: Natural language query.
            video_id: Filter by video ID.
            speaker: Filter by speaker label.
            objects: Filter by detected objects.
            start_time: Minimum timestamp filter.
            end_time: Maximum timestamp filter.
            top_k: Override default number of results.
            search_type: "semantic", "keyword", or "hybrid".

        Returns:
            RetrievalResponse with ranked results.
        """
        k = top_k or self._top_k
        results: list[RetrievalResult] = []

        if search_type in ("semantic", "hybrid"):
            semantic_results = self._semantic_search(
                query, video_id, speaker, objects, start_time, end_time, k
            )
            results.extend(semantic_results)

        if search_type in ("keyword", "hybrid"):
            keyword_results = self._keyword_search(query, video_id, k)
            results.extend(keyword_results)

        # Deduplicate and merge scores
        merged = self._merge_results(results)

        # Sort by score descending
        merged.sort(key=lambda r: r.score, reverse=True)
        merged = merged[:k]

        logger.info(
            "Retrieval complete",
            extra={
                "query": query[:50],
                "type": search_type,
                "results": len(merged),
                "video_id": video_id,
            },
        )

        return RetrievalResponse(
            results=merged,
            query=query,
            total_results=len(merged),
            search_type=search_type,
        )

    async def retrieve_hierarchical(
        self,
        query: str,
        video_id: str | None = None,
        top_k: int | None = None,
    ) -> RetrievalResponse:
        """
        Hierarchical retrieval: search summaries first, then drill into chunks.

        1. Search the summaries collection for broad matches.
        2. Use matched summary time ranges to find detailed chunks.
        3. Merge and rank all results.
        """
        k = top_k or self._top_k

        # Step 1: Search summaries
        where = {"video_id": video_id} if video_id else None
        summary_results = self._vector_store.query_summaries(
            query_text=query, n_results=3, where=where
        )

        # Step 2: Get time ranges from summary matches
        time_ranges: list[tuple[float, float]] = []
        if summary_results and summary_results.get("metadatas"):
            for meta_list in summary_results["metadatas"]:
                for meta in meta_list:
                    start = meta.get("start_time", 0)
                    end = meta.get("end_time", 0)
                    if start < end:
                        time_ranges.append((float(start), float(end)))

        # Step 3: Search chunks within those time ranges + general search
        all_results: list[RetrievalResult] = []

        # General semantic search
        semantic = self._semantic_search(query, video_id, None, None, None, None, k)
        all_results.extend(semantic)

        # Targeted search in summary time ranges
        for start, end in time_ranges:
            targeted = self._semantic_search(query, video_id, None, None, start, end, 3)
            all_results.extend(targeted)

        merged = self._merge_results(all_results)
        merged.sort(key=lambda r: r.score, reverse=True)
        merged = merged[:k]

        return RetrievalResponse(
            results=merged,
            query=query,
            total_results=len(merged),
            search_type="hierarchical",
        )

    def _semantic_search(
        self,
        query: str,
        video_id: str | None,
        speaker: str | None,
        objects: list[str] | None,
        start_time: float | None,
        end_time: float | None,
        k: int,
    ) -> list[RetrievalResult]:
        """Perform semantic search with metadata filters."""
        where: dict[str, Any] = {}
        where_conditions: list[dict[str, Any]] = []

        if video_id:
            where_conditions.append({"video_id": {"$eq": video_id}})
        if speaker:
            where_conditions.append({"speaker": {"$eq": speaker}})
        if start_time is not None:
            where_conditions.append({"start_time": {"$gte": start_time}})
        if end_time is not None:
            where_conditions.append({"end_time": {"$lte": end_time}})

        if len(where_conditions) == 1:
            where = where_conditions[0]
        elif len(where_conditions) > 1:
            where = {"$and": where_conditions}

        try:
            results = self._vector_store.query_chunks(
                query_text=query,
                n_results=k,
                where=where if where else None,
            )
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return []

        retrieval_results: list[RetrievalResult] = []
        if results and results.get("ids"):
            for i, chunk_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i] if results.get("distances") else 0
                # ChromaDB cosine distance: lower = more similar
                score = max(0, 1.0 - distance)

                if score < self._similarity_threshold:
                    continue

                doc = results["documents"][0][i] if results.get("documents") else ""
                meta = results["metadatas"][0][i] if results.get("metadatas") else {}

                retrieval_results.append(RetrievalResult(
                    chunk_id=chunk_id,
                    text=doc,
                    score=score,
                    metadata=meta,
                    source="semantic",
                ))

        return retrieval_results

    def _keyword_search(
        self, query: str, video_id: str | None, k: int
    ) -> list[RetrievalResult]:
        """Perform full-text keyword search via SQLite FTS5."""
        try:
            # Clean query for FTS5
            clean_query = " OR ".join(
                word for word in query.split() if len(word) > 2
            )
            if not clean_query:
                return []

            chunk_ids = self._metadata_store.search_chunks_fts(clean_query, video_id)
        except Exception as e:
            logger.debug(f"Keyword search failed: {e}")
            return []

        results: list[RetrievalResult] = []
        for chunk_id in chunk_ids[:k]:
            chunk = self._metadata_store.get_chunk_by_id(chunk_id)
            if chunk:
                text_parts = []
                if chunk.transcript:
                    text_parts.append(chunk.transcript)
                if chunk.caption:
                    text_parts.append(chunk.caption)
                if chunk.summary:
                    text_parts.append(chunk.summary)

                results.append(RetrievalResult(
                    chunk_id=chunk_id,
                    text=" ".join(text_parts),
                    score=0.5,  # Fixed score for keyword matches
                    metadata={
                        "video_id": chunk.video_id,
                        "start_time": chunk.start_time,
                        "end_time": chunk.end_time,
                        "speaker": chunk.speaker or "",
                        "objects": ", ".join(chunk.objects) if chunk.objects else "",
                    },
                    source="keyword",
                ))

        return results

    def _merge_results(self, results: list[RetrievalResult]) -> list[RetrievalResult]:
        """Deduplicate results and merge scores from different sources."""
        merged: dict[str, RetrievalResult] = {}

        for r in results:
            if r.chunk_id in merged:
                existing = merged[r.chunk_id]
                # Weighted merge of scores
                if r.source == "semantic":
                    existing.score = max(
                        existing.score,
                        r.score * self._hybrid_alpha,
                    )
                elif r.source == "keyword":
                    existing.score = max(
                        existing.score,
                        r.score * (1.0 - self._hybrid_alpha),
                    )
                existing.source = "hybrid"
            else:
                merged[r.chunk_id] = r

        return list(merged.values())
