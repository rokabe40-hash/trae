"""Multi-source parallel retrieval and result fusion."""

import asyncio
from dataclasses import dataclass, field

from src.agents.task_decomposer import SourceType
from src.core.run_logger import RunLogger


@dataclass
class RetrievalResult:
    source_type: SourceType
    query: str
    chunks: list[dict] = field(default_factory=list)


@dataclass
class FusedResult:
    query: str
    chunks: list[dict] = field(default_factory=list)
    source_breakdown: dict[str, int] = field(default_factory=dict)


class BaseRetriever:
    """Abstract retriever for a single knowledge source."""

    def __init__(self, source_type: SourceType):
        self.source_type = source_type

    async def retrieve(self, query: str, top_k: int = 10) -> RetrievalResult:
        raise NotImplementedError


class MultiSourceFusion:
    """Orchestrates parallel retrieval across sources and fuses results."""

    def __init__(
        self,
        retrievers: dict[SourceType, BaseRetriever],
        reranker=None,
        run_logger: RunLogger | None = None,
    ):
        self.retrievers = retrievers
        self.reranker = reranker
        self.run_logger = run_logger

    async def retrieve_and_fuse(
        self, query: str, source_types: list[SourceType], top_k: int = 10
    ) -> FusedResult:
        tasks = [
            self.retrievers[st].retrieve(query, top_k)
            for st in source_types
            if st in self.retrievers
        ]
        results: list[RetrievalResult] = await asyncio.gather(*tasks)

        all_chunks = []
        for r in results:
            for chunk in r.chunks:
                chunk["_source_type"] = r.source_type.value
            all_chunks.extend(r.chunks)

        fused = self._reciprocal_rank_fusion(results)
        if self.reranker:
            fused = await self.reranker.rerank(query, fused, top_k)

        source_breakdown = {}
        for r in results:
            source_breakdown[r.source_type.value] = len(r.chunks)

        if self.run_logger:
            self.run_logger.event(
                "retrieval_fused",
                {
                    "query": query,
                    "source_breakdown": source_breakdown,
                    "fused_count": len(fused),
                    "top_k": top_k,
                },
            )

        return FusedResult(
            query=query,
            chunks=fused[:top_k],
            source_breakdown=source_breakdown,
        )

    def _reciprocal_rank_fusion(
        self, results: list[RetrievalResult], k: int = 60
    ) -> list[dict]:
        """Merge ranked lists from multiple retrievers using RRF."""
        scores: dict[str, float] = {}
        chunks_map: dict[str, dict] = {}

        for r in results:
            for rank, chunk in enumerate(r.chunks):
                chunk_id = chunk.get("id", chunk.get("content", "")[:64])
                scores[chunk_id] = scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)
                chunks_map[chunk_id] = chunk

        sorted_ids = sorted(scores, key=scores.get, reverse=True)
        for chunk_id, chunk in chunks_map.items():
            chunk["_fusion_score"] = scores[chunk_id]

        return [chunks_map[cid] for cid in sorted_ids]
