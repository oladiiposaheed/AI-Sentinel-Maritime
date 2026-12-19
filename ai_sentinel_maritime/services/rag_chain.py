from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from services.config import get_settings
from services.logger import configure_logging, get_logger
from services.pdf_indexer import PdfFaissIndexer, build_indexer
from services.retrieval import (
    MaritimeRetriever,
    RetrievalResult,
    build_sentinel_retriever,
)
from services.retrieval_types import Chunk
from services.schemas import ChatTurn, PdfSourceChunk

logger = get_logger('nimasa.rag_chain')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PAGE_RE = re.compile(r'p\.(\d+)', re.IGNORECASE)

SYSTEM_PROMPT = (
    'You are a clear, accurate, and professional maritime compliance assistant for NIMASA.\n\n'
    'CRITICAL INSTRUCTIONS:\n'
    '1. Ground every factual claim strictly in the provided source passages.\n'
    '2. NEVER use inline citations, passage numbers, or filenames in your final answer. Do NOT write "Passage 1", "(doc.pdf, p.5)", or "page 10". The system will automatically display the sources.\n'
    '3. Do NOT include a "Sources", "References", or "Citations" section. Stop generating text immediately after the final sentence.\n'
    '4. THE THREE PILLARS OF CABOTAGE: If the user asks for the "three pillars of cabotage", you must state that the three statutory pillars are: (1) Vessel Ownership (wholly owned by Nigerians), (2) Vessel Crewing (wholly manned by Nigerians), and (3) Vessel Building (built in Nigeria). Use the context passages to support these points.\n'
    '5. ACRONYMS: If the user asks to spell or define an acronym (e.g., "What does CVFF stand for?"), answer using your general knowledge. CVFF = Cabotage Vessel Financing Fund. NIMASA = Nigerian Maritime Administration and Safety Agency. If asked to spell it, spell the letters with spaces (e.g., C V F F).\n'
    '6. If the user asks what an enforcement officer should do, look for enforcement powers in the context (e.g., Section 31 of the Cabotage Act allows officers to board, search, and detain).\n'
    '7. If the provided passages DO NOT contain the answer for a specific factual rule, penalty, or scenario, state exactly: "The provided documents do not contain information on [topic]." Do NOT guess.\n'
    '8. SUMMARIZATION: If your answer is long or contains multiple points, end with a brief concluding sentence (e.g., "In summary, ..."). If the answer is a single direct fact, do NOT add a summary.'
)

USER_PROMPT_TEMPLATE = (
    'Conversation History:\n{history}\n\n'
    'User Question:\n{query}\n\n'
    'Additional Context:\n{extra_context}\n\n'
    'Retrieved Source Passages:\n{context}'
)


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def _is_fallback_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            '404', '408', '429', '500', '502', '503', '504',
            'rate limit', 'unavailable', 'model_not_found', 'decommissioned',
        )
    )


def _strip_inline_citations(text: str) -> str:
    cleaned = re.sub(r'【[^】]+】', '', text or '')
    cleaned = re.sub(r'(?im)^\s*(?:Sources?|References?|Citations?)\s*:?\s*$.*', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'(?im)^\s*\[(?:Passage|Chunk|Context Block|Source)\s*\d+[^\]]*\]\s*', '', cleaned)
    cleaned = re.sub(
        r'\s*\((?:[^()\n]*\.pdf[^()\n]*,?\s*p\.?\s*(?:\d+|n/a)|Passage\s*\d+|Source\s*\d+)\)',
        '',
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r'(?i)\b(?:Passage|Source|Document|Chunk)\s*\d+\s*[,.:-]?\s*', '', cleaned)
    cleaned = re.sub(r'(?i)\bp\.\s*\d+\b', '', cleaned)
    cleaned = re.sub(r'(?i)\bpage\s*\d+\b', '', cleaned)
    cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


def _normalize_sequential_numbering(text: str) -> str:
    lines = (text or '').splitlines()
    out: list[str] = []
    counter = 0
    in_code_block = False

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith('```'):
            in_code_block = not in_code_block
            counter = 0
            out.append(line)
            continue

        if in_code_block or not stripped:
            out.append(line)
            continue

        match = re.match(r'^(\s*)(\d+)([.)])(\s+.*)$', line)
        if match:
            indent, _, punct, rest = match.groups()
            if len(indent) == 0:
                counter += 1
                out.append(f'{counter}{punct}{rest}')
            else:
                out.append(line)
        else:
            if not re.match(r'^\s{2,}', line):
                counter = 0
            out.append(line)

    return '\n'.join(out).strip()


def _normalize_history(history: list[ChatTurn] | list[dict[str, Any]] | None) -> list[dict[str, str]]:
    if not history:
        return []
    normalized: list[dict[str, str]] = []
    for item in history:
        if isinstance(item, ChatTurn):
            role = item.role
            content = item.content
        elif isinstance(item, dict):
            role = str(item.get('role') or 'user').strip().lower()
            content = str(item.get('content') or '')
        else:
            continue
        cleaned = ' '.join(content.split()).strip()
        if cleaned:
            normalized.append({'role': role, 'content': cleaned})
    return normalized


def _format_history(history: list[dict[str, str]]) -> str:
    if not history:
        return 'None.'
    return '\n'.join(f'- {turn["role"].capitalize()}: {turn["content"]}' for turn in history)


def _format_extra_context(extra_context: dict[str, Any] | str | None) -> str:
    if extra_context is None:
        return 'None.'
    if isinstance(extra_context, str):
        cleaned = ' '.join(extra_context.split()).strip()
        return cleaned if cleaned else 'None.'
    if not extra_context:
        return 'None.'
    lines: list[str] = []
    for key, val in extra_context.items():
        if val is None or str(val).strip() == '':
            continue
        rendered = json.dumps(val, ensure_ascii=True) if isinstance(val, (dict, list)) else str(val).strip()
        lines.append(f'- {key}: {rendered}')
    return '\n'.join(lines) if lines else 'None.'


def _parse_page_number(section_path: str | None) -> int | None:
    if not section_path:
        return None
    match = _PAGE_RE.search(section_path)
    if match:
        return int(match.group(1))
    word_match = re.search(r'page\s*(\d+)', section_path, re.IGNORECASE)
    return int(word_match.group(1)) if word_match else None


def chunks_to_pdf_chunks(chunks: list[Chunk]) -> list[PdfSourceChunk]:
    converted: list[PdfSourceChunk] = []
    for chunk in chunks:
        page_num = (
            chunk.page
            if getattr(chunk, 'page', None) is not None
            else _parse_page_number(chunk.section_path)
        )
        converted.append(
            PdfSourceChunk(
                content=chunk.text,
                source_pdf=chunk.source_name,
                page_number=page_num,
                score=float(chunk.score),
            )
        )
    return converted


class MaritimeRagChain:
    def __init__(self, retriever: MaritimeRetriever | None = None) -> None:
        settings = get_settings()
        self.retriever = retriever or build_sentinel_retriever()
        self.top_k = max(1, int(settings.retrieval_top_k or settings.top_k or 5))
        self.default_method = (settings.retrieval_method or 'hybrid_reranked').strip().lower()

        self.groq_api_key = (os.getenv('GROQ_API_KEY') or settings.groq_api_key or '').strip()
        self.jina_api_key = (os.getenv('JINA_API_KEY') or settings.jina_api_key or '').strip()
        self.chat_url = (
            os.getenv('CHAT_URL')
            or settings.chat_url
            or 'https://api.groq.com/openai/v1/chat/completions'
        ).strip()

        raw_models = (
            os.getenv('CHAT_MODELS')
            or settings.chat_models
            or 'openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3-32b'
        )
        self.model_candidates = [m.strip() for m in str(raw_models).split(',') if m.strip()]
        self.temperature = float(os.getenv('LLM_TEMPERATURE') or settings.llm_temperature or 0.1)
        self.max_tokens = max(256, int(os.getenv('LLM_MAX_TOKENS') or 1024))
        self.request_timeout = max(5.0, float(os.getenv('REQUEST_TIMEOUT') or settings.request_timeout or 35.0))

    def _resolve_api_key(self) -> str:
        if 'api.groq.com' in self.chat_url:
            if not self.groq_api_key:
                raise RuntimeError('GROQ_API_KEY is not configured.')
            return self.groq_api_key
        if not self.jina_api_key:
            raise RuntimeError('JINA_API_KEY is not configured.')
        return self.jina_api_key

    def _call_chat_api(self, model_name: str, system_prompt: str, user_prompt: str) -> str:
        api_key = self._resolve_api_key()
        body: dict[str, Any] = {
            'model': model_name,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ],
        }
        # gpt-oss models default to "medium" reasoning effort on Groq, adding
        # hidden reasoning tokens (~0.5-1.5s). Low effort is plenty for
        # grounded compliance answers and keeps chat/voice responsive.
        if 'gpt-oss' in model_name.lower():
            body['reasoning_effort'] = 'low'

        payload = json.dumps(body).encode('utf-8')
        ssl_ctx = ssl.create_default_context()
        last_exc: Exception | None = None

        for attempt in range(1, 3):
            req = Request(
                self.chat_url,
                data=payload,
                headers={
                    'Content-Type': 'application/json',
                    'Authorization': f'Bearer {api_key}',
                    'User-Agent': 'ai-sentinel-maritime/1.0',
                },
                method='POST',
            )
            try:
                with urlopen(req, timeout=self.request_timeout, context=ssl_ctx) as resp:
                    data = json.loads(resp.read().decode('utf-8'))
                choices = data.get('choices') or []
                if not choices:
                    raise RuntimeError('Chat API returned no choices.')
                content = str(((choices[0].get('message') or {}).get('content')) or '').strip()
                if not content:
                    raise RuntimeError('Chat API returned empty content.')
                return content
            except HTTPError as exc:
                last_exc = exc
                # 429/5xx fail fast so _invoke_with_fallback jumps to the
                # next model immediately. Only retry a genuine 408 timeout.
                if exc.code != 408 or attempt >= 2:
                    raise
            except Exception as exc:
                last_exc = exc
                if attempt >= 2:
                    raise
            time.sleep(0.1)

        if last_exc is not None:
            raise last_exc
        raise RuntimeError('Chat API request failed.')

    def _invoke_with_fallback(self, system_prompt: str, user_prompt: str) -> str:
        if not self.model_candidates:
            raise RuntimeError('No chat models configured.')
        last_error: Exception | None = None
        for idx, model_name in enumerate(self.model_candidates):
            try:
                text = self._call_chat_api(model_name, system_prompt, user_prompt)
                if idx > 0:
                    logger.info('rag_fallback_model_used', model=model_name)
                return text
            except Exception as exc:
                last_error = exc
                if _is_fallback_error(exc):
                    logger.warning('rag_model_fallback', model=model_name, error=str(exc))
                    continue
                raise
        if last_error is not None:
            raise last_error
        raise RuntimeError('All configured chat models failed.')

    def _build_retrieval_query(
        self,
        query: str,
        history: list[dict[str, str]],
        extra_context: dict[str, Any] | str | None,
    ) -> str:
        parts = [query]
        recent_user_turns = [t['content'] for t in history if t['role'] == 'user'][-2:]
        if recent_user_turns:
            parts.append('Prior context: ' + ' | '.join(recent_user_turns))
        formatted_extra = _format_extra_context(extra_context)
        if formatted_extra != 'None.':
            parts.append(formatted_extra)
        return '\n'.join(parts)

    async def _aretrieve_chunks(
        self,
        query: str,
        top_k: int,
        history: list[dict[str, str]],
        extra_context: dict[str, Any] | str | None = None,
    ) -> tuple[list[PdfSourceChunk], int]:
        if self.retriever is None:
            return [], 0
        retrieval_query = self._build_retrieval_query(query, history, extra_context)
        result: RetrievalResult = await self.retriever.retrieve_with_retry(
            query=retrieval_query,
            top_k=top_k,
        )
        return chunks_to_pdf_chunks(result.chunks)[:top_k], result.attempts

    def _format_context(self, chunks: list[PdfSourceChunk]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            page_label = f'p.{chunk.page_number}' if chunk.page_number is not None else 'p.N/A'
            source_label = chunk.source_pdf or 'unknown.pdf'
            snippet = (chunk.content or '').strip()[:900]
            blocks.append(f'[Passage {idx}] source_pdf={source_label} | {page_label}\n{snippet}')
        return '\n\n'.join(blocks)

    def _format_citations(self, chunks: list[PdfSourceChunk]) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        seen: set[tuple[str, Any]] = set()
        for chunk in chunks:
            key = (chunk.source_pdf, chunk.page_number)
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                {
                    'source_pdf': chunk.source_pdf,
                    'page_number': chunk.page_number,
                    'score': chunk.score,
                }
            )
        return citations

    def _clean_output(self, text: str) -> str:
        return _normalize_sequential_numbering(_strip_inline_citations(text))

    def _synthesize_from_chunks(
        self,
        cleaned_query: str,
        chunks: list[PdfSourceChunk],
        attempts: int,
        mode: str,
        history: list[dict[str, str]],
        extra_context: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        if not chunks:
            return {
                'query': cleaned_query,
                'answer': 'The provided documents do not contain information on this topic.',
                'citations': [],
                'chunks': [],
                'method': mode,
                'grounded': False,
                'missing_aspects': ['Matching passages in indexed documents'],
                'coverage_complete': False,
                'retrieval_attempts': attempts,
            }

        context_text = self._format_context(chunks)
        formatted_history = _format_history(history)
        formatted_extra = _format_extra_context(extra_context)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            history=formatted_history,
            query=cleaned_query,
            extra_context=formatted_extra,
            context=context_text,
        )

        try:
            draft = self._invoke_with_fallback(SYSTEM_PROMPT, user_prompt).strip()
            final_answer = self._clean_output(draft)
            grounded = True
        except Exception as exc:
            logger.error('rag_generation_failed', error=str(exc))
            final_answer = (
                'Unable to generate a response right now due to an upstream model error. '
                'Please retry.'
            )
            grounded = False

        no_answer_phrases = [
            "do not contain", "do not specify", "not provided", "not mentioned",
            "does not contain", "does not specify", "not detailed in the provided",
            "not addressed", "not explicitly mentioned", "not found in the documents"
        ]
        is_no_answer = any(phrase in final_answer.lower() for phrase in no_answer_phrases)

        final_citations = [] if is_no_answer else self._format_citations(chunks)

        return {
            'query': cleaned_query,
            'answer': final_answer,
            'citations': final_citations,
            'chunks': chunks if not is_no_answer else [],
            'method': mode,
            'grounded': grounded and not is_no_answer,
            'missing_aspects': ['Matching passages in indexed documents'] if is_no_answer else [],
            'coverage_complete': not is_no_answer,
            'retrieval_attempts': attempts,
        }

    async def aanswer(
        self,
        query: str,
        top_k: int | None = None,
        method: str | None = None,
        extra_context: dict[str, Any] | str | None = None,
        history: list[ChatTurn] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cleaned_query = (query or '').strip()
        mode = (method or self.default_method).strip().lower()
        normalized_history = _normalize_history(history)

        if not cleaned_query:
            return {
                'query': query,
                'answer': 'Please provide a question to search the indexed documents.',
                'citations': [],
                'chunks': [],
                'method': mode,
                'grounded': False,
                'missing_aspects': [],
                'coverage_complete': True,
                'retrieval_attempts': 0,
            }

        k = max(1, int(top_k if top_k is not None else self.top_k))
        chunks, attempts = await self._aretrieve_chunks(
            query=cleaned_query,
            top_k=k,
            history=normalized_history,
            extra_context=extra_context,
        )
        return await asyncio.to_thread(
            self._synthesize_from_chunks,
            cleaned_query=cleaned_query,
            chunks=chunks,
            attempts=attempts,
            mode=mode,
            history=normalized_history,
            extra_context=extra_context,
        )

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        method: str | None = None,
        extra_context: dict[str, Any] | str | None = None,
        history: list[ChatTurn] | list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cleaned_query = (query or '').strip()
        mode = (method or self.default_method).strip().lower()
        normalized_history = _normalize_history(history)

        if not cleaned_query:
            return {
                'query': query,
                'answer': 'Please provide a question to search the indexed documents.',
                'citations': [],
                'chunks': [],
                'method': mode,
                'grounded': False,
                'missing_aspects': [],
                'coverage_complete': True,
                'retrieval_attempts': 0,
            }

        k = max(1, int(top_k if top_k is not None else self.top_k))
        try:
            asyncio.get_running_loop()
            raise RuntimeError('Use await chain.aanswer(...) inside an active event loop.')
        except RuntimeError as exc:
            if 'Use await chain.aanswer' in str(exc):
                raise
            chunks, attempts = asyncio.run(
                self._aretrieve_chunks(
                    query=cleaned_query,
                    top_k=k,
                    history=normalized_history,
                    extra_context=extra_context,
                )
            )
        return self._synthesize_from_chunks(
            cleaned_query=cleaned_query,
            chunks=chunks,
            attempts=attempts,
            mode=mode,
            history=normalized_history,
            extra_context=extra_context,
        )


def build_rag_chain(
    retriever: MaritimeRetriever | None = None,
    indexer: PdfFaissIndexer | None = None,
) -> MaritimeRagChain:
    resolved_retriever = retriever or build_sentinel_retriever(
        manifest_path=(indexer._chunks_file if indexer is not None else None)
    )
    return MaritimeRagChain(retriever=resolved_retriever)


build_adaptive_rag_chain = build_rag_chain