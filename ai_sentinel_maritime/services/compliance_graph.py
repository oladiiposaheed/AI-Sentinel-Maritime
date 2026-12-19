from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Any, TypedDict
import structlog

from services.rag_chain import MaritimeRagChain, build_adaptive_rag_chain

logger = structlog.get_logger(__name__)

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    END = '__end__'
    START = '__start__'
    StateGraph = None
    LANGGRAPH_AVAILABLE = False


class ComplianceGraphState(TypedDict, total=False):
    '''Shared state flowing through the maritime compliance LangGraph.'''

    question: str
    vessel_class: str | None
    detection_context: dict[str, Any] | str | None
    top_k: int | None
    method: str | None
    merged_context: dict[str, Any] | str | None
    raw_result: dict[str, Any]
    answer: str
    citations: list[str]
    missing_aspects: list[str]
    coverage_complete: bool
    retrieval_attempts: int
    retrieved_chunks: int
    grounded: bool


@lru_cache(maxsize=1)
def _get_graph_rag_chain() -> MaritimeRagChain:
    '''Return a cached adaptive MaritimeRagChain instance for graph executions.'''
    return build_adaptive_rag_chain()


def _resolve_chain(rag_chain: MaritimeRagChain | None = None) -> MaritimeRagChain:
    '''Resolve an explicit rag_chain override or fall back to the cached chain.'''
    return rag_chain if rag_chain is not None else _get_graph_rag_chain()


def _format_citations(raw_citations: Any) -> list[str]:
    '''Normalize citation entries into readable strings.'''
    formatted: list[str] = []
    for item in raw_citations or []:
        if isinstance(item, str):
            formatted.append(item)
        elif isinstance(item, dict):
            source = item.get('source_pdf')
            page = item.get('page_number')
            if source and page is not None:
                formatted.append(f'({source}, p.{page})')
            elif source:
                formatted.append(str(source))
    return formatted


def _prepare_context_node(state: ComplianceGraphState) -> dict[str, Any]:
    '''Merge vessel class and detection telemetry into a single context payload.'''
    vessel_class = state.get('vessel_class')
    det_ctx = state.get('detection_context')

    if isinstance(det_ctx, dict):
        merged = dict(det_ctx)
        if vessel_class and 'vessel_class' not in merged:
            merged['vessel_class'] = vessel_class
        return {'merged_context': merged}

    if isinstance(det_ctx, str) and det_ctx.strip():
        if vessel_class:
            return {'merged_context': f'vessel_class: {vessel_class.strip()}; {det_ctx.strip()}'}
        return {'merged_context': det_ctx.strip()}

    if vessel_class and vessel_class.strip():
        return {'merged_context': {'vessel_class': vessel_class.strip()}}

    return {'merged_context': None}


def _retrieve_and_generate_node(
    state: ComplianceGraphState,
    rag_chain: MaritimeRagChain | None = None,
) -> dict[str, Any]:
    '''Execute MaritimeRagChain.answer against the indexed compliance corpus.'''
    question = str(state.get('question') or '').strip()
    top_k = state.get('top_k')
    method = state.get('method')
    merged_context = state.get('merged_context')

    chain = _resolve_chain(rag_chain)
    raw = chain.answer(
        query=question,
        top_k=top_k,
        method=method,
        detection_context=merged_context,
    )
    chunks = raw.get('chunks') or []
    citations = _format_citations(raw.get('citations'))

    return {
        'raw_result': raw,
        'answer': str(raw.get('answer') or ''),
        'citations': citations,
        'missing_aspects': list(raw.get('missing_aspects') or []),
        'coverage_complete': bool(raw.get('coverage_complete', True)),
        'retrieval_attempts': int(raw.get('retrieval_attempts') or 0),
        'retrieved_chunks': len(chunks),
    }


async def _aretrieve_and_generate_node(
    state: ComplianceGraphState,
    rag_chain: MaritimeRagChain | None = None,
) -> dict[str, Any]:
    '''Asynchronously execute MaritimeRagChain.aanswer against the compliance corpus.'''
    question = str(state.get('question') or '').strip()
    top_k = state.get('top_k')
    method = state.get('method')
    merged_context = state.get('merged_context')

    chain = _resolve_chain(rag_chain)
    raw = await chain.aanswer(
        query=question,
        top_k=top_k,
        method=method,
        detection_context=merged_context,
    )
    chunks = raw.get('chunks') or []
    citations = _format_citations(raw.get('citations'))

    return {
        'raw_result': raw,
        'answer': str(raw.get('answer') or ''),
        'citations': citations,
        'missing_aspects': list(raw.get('missing_aspects') or []),
        'coverage_complete': bool(raw.get('coverage_complete', True)),
        'retrieval_attempts': int(raw.get('retrieval_attempts') or 0),
        'retrieved_chunks': len(chunks),
    }


def _verify_grounding_node(state: ComplianceGraphState) -> dict[str, Any]:
    '''Flag groundedness based on retrieved chunks and source citations.'''
    retrieved_chunks = int(state.get('retrieved_chunks') or 0)
    citations = state.get('citations') or []
    is_grounded = bool(retrieved_chunks > 0 and citations)
    logger.info(
        'compliance_graph_completed',
        grounded=is_grounded,
        retrieved_chunks=retrieved_chunks,
        citations_count=len(citations),
        retrieval_attempts=int(state.get('retrieval_attempts') or 0),
        missing_count=len(state.get('missing_aspects') or []),
    )
    return {'grounded': is_grounded}


def build_compliance_graph(rag_chain: MaritimeRagChain | None = None) -> Any:
    '''Compile a LangGraph StateGraph when LangGraph is available.'''
    if not LANGGRAPH_AVAILABLE or StateGraph is None:
        return None

    async def _synth_step(state: ComplianceGraphState) -> dict[str, Any]:
        return await _aretrieve_and_generate_node(state, rag_chain=rag_chain)

    builder = StateGraph(ComplianceGraphState)
    builder.add_node('prepare_context', _prepare_context_node)
    builder.add_node('retrieve_and_synthesize', _synth_step)
    builder.add_node('verify_grounding', _verify_grounding_node)

    builder.add_edge(START, 'prepare_context')
    builder.add_edge('prepare_context', 'retrieve_and_synthesize')
    builder.add_edge('retrieve_and_synthesize', 'verify_grounding')
    builder.add_edge('verify_grounding', END)

    return builder.compile()


@lru_cache(maxsize=1)
def _build_default_compiled_graph() -> Any:
    '''Compile and cache the default LangGraph StateGraph.'''
    return build_compliance_graph(rag_chain=None)


async def arun_compliance_graph(
    question: str,
    vessel_class: str | None = None,
    detection_context: dict[str, Any] | str | None = None,
    top_k: int | None = None,
    method: str | None = None,
    rag_chain: MaritimeRagChain | None = None,
) -> dict[str, Any]:
    '''Asynchronously run the compliance workflow through LangGraph or direct fallback.'''
    initial_state: ComplianceGraphState = {
        'question': question,
        'vessel_class': vessel_class,
        'detection_context': detection_context,
        'top_k': top_k,
        'method': method,
    }

    compiled = (
        build_compliance_graph(rag_chain=rag_chain)
        if rag_chain is not None
        else _build_default_compiled_graph()
    )
    if compiled is not None:
        final_state = await compiled.ainvoke(initial_state)
    else:
        s1 = _prepare_context_node(initial_state)
        s2 = await _aretrieve_and_generate_node({**initial_state, **s1}, rag_chain=rag_chain)
        s3 = _verify_grounding_node({**initial_state, **s1, **s2})
        final_state = {**initial_state, **s1, **s2, **s3}

    return {
        'answer': str(final_state.get('answer') or ''),
        'grounded': bool(final_state.get('grounded', False)),
        'citations': list(final_state.get('citations') or []),
        'missing_aspects': list(final_state.get('missing_aspects') or []),
        'coverage_complete': bool(final_state.get('coverage_complete', True)),
        'retrieval_attempts': int(final_state.get('retrieval_attempts') or 0),
        'retrieved_chunks': int(final_state.get('retrieved_chunks') or 0),
        'vessel_context': vessel_class,
    }


def run_compliance_graph(
    question: str,
    vessel_class: str | None = None,
    detection_context: dict[str, Any] | str | None = None,
    top_k: int | None = None,
    method: str | None = None,
    rag_chain: MaritimeRagChain | None = None,
) -> dict[str, Any]:
    '''Run the compliance workflow through LangGraph (with direct fallback if needed).'''
    initial_state: ComplianceGraphState = {
        'question': question,
        'vessel_class': vessel_class,
        'detection_context': detection_context,
        'top_k': top_k,
        'method': method,
    }

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            arun_compliance_graph(
                question=question,
                vessel_class=vessel_class,
                detection_context=detection_context,
                top_k=top_k,
                method=method,
                rag_chain=rag_chain,
            )
        )

    s1 = _prepare_context_node(initial_state)
    s2 = _retrieve_and_generate_node({**initial_state, **s1}, rag_chain=rag_chain)
    s3 = _verify_grounding_node({**initial_state, **s1, **s2})
    final_state = {**initial_state, **s1, **s2, **s3}

    return {
        'answer': str(final_state.get('answer') or ''),
        'grounded': bool(final_state.get('grounded', False)),
        'citations': list(final_state.get('citations') or []),
        'missing_aspects': list(final_state.get('missing_aspects') or []),
        'coverage_complete': bool(final_state.get('coverage_complete', True)),
        'retrieval_attempts': int(final_state.get('retrieval_attempts') or 0),
        'retrieved_chunks': int(final_state.get('retrieved_chunks') or 0),
        'vessel_context': vessel_class,
    }