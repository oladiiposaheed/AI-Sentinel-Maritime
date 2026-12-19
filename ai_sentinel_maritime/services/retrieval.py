from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from services.config import get_settings
from services.logger import get_logger
from services.pdf_indexer import build_indexer
from services.reranker_adapter import build_reranker
from services.retrieval_adapters import (
    BM25LexicalRetriever,
    FaissDenseRetriever,
    OpenAICompatibleStructuredClient,
    build_dense_retriever,
    build_lexical_retriever,
)
from services.retrieval_types import (
    Chunk,
    QueryPlan,
    RetrievalAudit,
    RetrievalEvaluation,
    SentinelRetrievalError,
)

logger = get_logger('nimasa.retrieval')

__all__ = [
    'LexicalRetriever',
    'DenseRetriever',
    'StructuredGenerator',
    'MaritimeRetriever',
    'RetrievalResult',
    'SentinelHybridRetriever',
    'AdaptiveRetriever',
    'SentinelAdaptiveRetriever',
    'build_sentinel_retriever',
    'build_retriever',
]

# Retrieval policy: recall wide, then rerank down to final_top_k.
# - per_query_top_k: how many candidates each of BM25/FAISS returns
# - rerank_pool: how many fused candidates the reranker sees
# - final_top_k: how many chunks reach the LLM
#
# Standard "wide recall -> rerank -> narrow" pattern. Replaces the previous
# hardcoded domain-hint approach with a semantic reranker that handles
# synonym drift (e.g. "penalties" vs "offence/fine/forfeiture").
DEFAULT_FETCH_K = 20
DEFAULT_RERANK_POOL = 15
EXPANSION_TOP_K_THRESHOLD = 5
EXPANSION_TIMEOUT_SECONDS = 4.0
_MIN_WORDS_FOR_SKIP = 5

_MARITIME_VOCABULARY = frozenset({
    'cabotage', 'surcharge', 'cvff', 'nimasa', 'waiver', 'waivers',
    'licence', 'licences', 'license', 'licenses',
    'merchant', 'shipping', 'vessel', 'vessels',
    'crewing', 'crewed', 'charterer', 'chartering',
    'tonnage', 'pollution', 'liability', 'remittance',
    'levy', 'levies', 'tariff', 'tariffs',
    'coastal', 'inland', 'coasting', 'nigerian', 'waters',
})


class LexicalRetriever(Protocol):
    async def search(self, query: str, top_k: int = 8) -> list[Chunk]: ...


class DenseRetriever(Protocol):
    async def search(self, query: str, top_k: int = 8) -> list[Chunk]: ...


class StructuredGenerator(Protocol):
    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type,
    ): ...


class MaritimeRetriever(Protocol):
    async def retrieve_with_retry(
        self,
        query: str,
        top_k: int | None = None,
    ) -> 'RetrievalResult': ...


@dataclass
class RetrievalResult:
    chunks: list[Chunk] = field(default_factory=list)
    audit: RetrievalAudit = field(default_factory=RetrievalAudit)
    attempts: int = 1

    @property
    def coverage(self) -> RetrievalEvaluation:
        return self.audit.evaluation


def _rrf_fuse(
    ranked_lists: list[list[Chunk]],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[Chunk]:
    '''Fuse multiple ranked chunk lists using Reciprocal Rank Fusion.'''
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}

    for chunk_list in ranked_lists:
        for rank, chunk in enumerate(chunk_list, start=1):
            key = chunk.chunk_id or f'{chunk.doc_id}:{chunk.section_path}:{rank}'
            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
            if key not in by_id:
                by_id[key] = chunk

    ordered_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    fused: list[Chunk] = []
    for key in ordered_keys[: max(1, top_k)]:
        base = by_id[key]
        fused.append(
            Chunk(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                text=base.text,
                source_name=base.source_name,
                section_path=base.section_path,
                score=float(scores[key]),
            )
        )
    return fused


class SentinelHybridRetriever:
    '''Combines BM25 lexical and dense FAISS via RRF, then reranks.'''

    def __init__(
        self,
        lexical_retriever: LexicalRetriever,
        dense_retriever: DenseRetriever,
        reranker: object | None = None,
        per_query_top_k: int = DEFAULT_FETCH_K,
        rerank_pool: int = DEFAULT_RERANK_POOL,
        final_top_k: int = 5,
        rrf_k: int = 60,
        max_concurrency: int = 2,
    ) -> None:
        self.lexical_retriever = lexical_retriever
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.per_query_top_k = max(1, int(per_query_top_k))
        self.rerank_pool = max(1, int(rerank_pool))
        self.final_top_k = max(1, int(final_top_k))
        self.rrf_k = max(1, int(rrf_k))
        self.max_concurrency = max(1, int(max_concurrency))

    async def _search_single_query(self, query: str, per_k: int) -> list[Chunk]:
        lex_chunks, dense_chunks = await asyncio.gather(
            self.lexical_retriever.search(query, top_k=per_k),
            self.dense_retriever.search(query, top_k=per_k),
        )
        return _rrf_fuse([lex_chunks, dense_chunks], rrf_k=self.rrf_k, top_k=per_k)

    async def hybrid_retrieve(
        self,
        queries: list[str],
        final_top_k: int | None = None,
    ) -> list[Chunk]:
        clean_queries = [q.strip() for q in (queries or []) if q and q.strip()]
        if not clean_queries:
            return []

        target_k = max(1, int(final_top_k or self.final_top_k))
        # Wide recall: fetch more per query so the reranker has a real pool.
        per_k = max(target_k, self.per_query_top_k)
        sem = asyncio.Semaphore(self.max_concurrency)

        async def _bounded(q: str) -> list[Chunk]:
            async with sem:
                return await self._search_single_query(q, per_k=per_k)

        per_query_lists = await asyncio.gather(*(_bounded(q) for q in clean_queries))
        # Keep the full rerank_pool after RRF so the reranker can reorder
        # candidates RRF ranked low (e.g. Section 35 for a "penalties" query).
        fused = _rrf_fuse(per_query_lists, rrf_k=self.rrf_k, top_k=self.rerank_pool)

        # Semantic rerank: cross-encoder scores each candidate against the
        # ORIGINAL user query text (not the expanded plan queries).
        if self.reranker is not None and fused:
            rerank_query = clean_queries[0]
            try:
                reranked = await asyncio.to_thread(
                    self.reranker.rerank,
                    rerank_query,
                    fused,
                    target_k,
                )
                if reranked:
                    return reranked
            except Exception as exc:
                logger.warning('rerank_failed_use_fused', error=str(exc))

        return fused[:target_k]


class AdaptiveRetriever:
    '''Hybrid + reranker retriever with vagueness-gated expansion.

    Expansion policy (drives only the LLM query planner):
      - thorough mode: top_k > 5
      - vague query:   short (<5 words) OR lacks maritime vocabulary
      - recovery:      first-pass returned zero chunks

    Synonym handling is the reranker's job, not hardcoded hints.
    '''

    def __init__(
        self,
        hybrid_retriever: SentinelHybridRetriever,
        structured_llm: StructuredGenerator | None = None,
        max_retries: int = 1,
        final_top_k: int = 5,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.structured_llm = structured_llm
        self.max_retries = max(0, int(max_retries))
        self.final_top_k = max(1, int(final_top_k))

    @staticmethod
    def _is_vague_query(query: str) -> bool:
        cleaned = [w.strip('.,?!:;()[]"\'') for w in (query or '').lower().split()]
        words = [w for w in cleaned if w]
        if not words:
            return True
        if len(words) < _MIN_WORDS_FOR_SKIP:
            return True
        return not any(w in _MARITIME_VOCABULARY for w in words)

    async def _plan_queries(self, query: str, allow_expansion: bool) -> list[str]:
        base = (query or '').strip()
        if not base:
            return []
        if not allow_expansion or self.structured_llm is None:
            return [base]
        try:
            plan: QueryPlan = await asyncio.wait_for(
                self.structured_llm.generate_structured(
                    system_prompt=(
                        'Generate at most 2 concise maritime regulatory search queries '
                        'covering the user question.'
                    ),
                    user_prompt=f'Question: {base}',
                    response_model=QueryPlan,
                ),
                timeout=EXPANSION_TIMEOUT_SECONDS,
            )
            expanded = [q.strip() for q in (plan.queries or []) if q and q.strip()]
            return [base, *[q for q in expanded if q.lower() != base.lower()][:1]]
        except Exception as exc:
            logger.warning('query_plan_fallback', error=str(exc))
            return [base]

    async def retrieve_with_retry(
        self,
        query: str,
        top_k: int | None = None,
    ) -> RetrievalResult:
        requested_k = max(1, int(top_k or self.final_top_k))
        effective_final_k = min(requested_k, self.final_top_k)

        thorough_mode = requested_k > EXPANSION_TOP_K_THRESHOLD
        vague = self._is_vague_query(query)
        allow_expansion = self.structured_llm is not None and (thorough_mode or vague)

        queries = await self._plan_queries(query, allow_expansion=allow_expansion)
        chunks = await self.hybrid_retriever.hybrid_retrieve(
            queries=queries,
            final_top_k=effective_final_k,
        )
        attempts = 1

        if not chunks and self.max_retries > 0 and not allow_expansion:
            attempts += 1
            retry_queries = await self._plan_queries(query, allow_expansion=True)
            chunks = await self.hybrid_retriever.hybrid_retrieve(
                queries=retry_queries,
                final_top_k=effective_final_k,
            )

        audit = RetrievalAudit(
            queries_used=queries,
            evaluation=RetrievalEvaluation(
                sufficient=bool(chunks),
                reason='ok' if chunks else 'no_chunks_found',
            ),
        )
        return RetrievalResult(chunks=chunks, audit=audit, attempts=attempts)


SentinelAdaptiveRetriever = AdaptiveRetriever


def build_sentinel_retriever(
    manifest_path: Path | None = None,
    per_query_top_k: int = DEFAULT_FETCH_K,
    rerank_pool: int = DEFAULT_RERANK_POOL,
    final_top_k: int = 5,
    max_retries: int = 1,
    max_concurrency: int = 2,
) -> AdaptiveRetriever:
    '''Build an AdaptiveRetriever with BM25 + FAISS + Jina reranker.'''
    settings = get_settings()
    indexer = build_indexer()
    resolved_manifest = Path(manifest_path) if manifest_path else indexer._chunks_file

    lexical: BM25LexicalRetriever = build_lexical_retriever(resolved_manifest)
    dense: FaissDenseRetriever = build_dense_retriever(indexer)
    reranker = build_reranker()

    per_k = int(getattr(settings, 'retrieval_fetch_k', None) or per_query_top_k)
    final_k = int(getattr(settings, 'retrieval_top_k', None) or final_top_k)
    retries = int(getattr(settings, 'retrieval_max_retries', None) or max_retries)
    concurrency = int(getattr(settings, 'retrieval_max_concurrency', None) or max_concurrency)

    hybrid = SentinelHybridRetriever(
        lexical_retriever=lexical,
        dense_retriever=dense,
        reranker=reranker,
        per_query_top_k=max(1, per_k),
        rerank_pool=max(1, rerank_pool),
        final_top_k=max(1, final_k),
        max_concurrency=max(1, concurrency),
    )

    structured_llm: StructuredGenerator | None = None
    try:
        structured_llm = OpenAICompatibleStructuredClient.from_settings()
    except SentinelRetrievalError:
        structured_llm = None

    logger.info(
        'sentinel_adaptive_retriever_built',
        manifest_path=str(resolved_manifest),
        per_query_top_k=hybrid.per_query_top_k,
        rerank_pool=hybrid.rerank_pool,
        final_top_k=hybrid.final_top_k,
        reranker_enabled=reranker is not None,
        max_retries=max(0, min(retries, 1)),
        max_concurrency=hybrid.max_concurrency,
    )
    return AdaptiveRetriever(
        hybrid_retriever=hybrid,
        structured_llm=structured_llm,
        max_retries=max(0, min(retries, 1)),
        final_top_k=hybrid.final_top_k,
    )


build_retriever = build_sentinel_retriever