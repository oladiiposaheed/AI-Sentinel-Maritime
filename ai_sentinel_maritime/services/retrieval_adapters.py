from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import re
import ssl
import time
from typing import Any, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel

from services.config import get_settings
from services.logger import get_logger
from services.pdf_indexer import PdfFaissIndexer, build_indexer
from services.retrieval_types import Chunk, SentinelRetrievalError

logger = get_logger('nimasa.retrieval_adapters')

ModelT = TypeVar('ModelT', bound=BaseModel)

_TOKEN_RE = re.compile(r'[a-z0-9]+')

__all__ = [
    'BM25LexicalRetriever',
    'FaissDenseRetriever',
    'OpenAICompatibleStructuredClient',
    'build_lexical_retriever',
    'build_dense_retriever',
]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or '').lower())


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or '').strip()
    if cleaned.startswith('```'):
        lines = cleaned.splitlines()
        cleaned = '\n'.join(
            line for line in lines if not line.strip().startswith('```')
        ).strip()
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    return json.loads(cleaned)


class BM25LexicalRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._doc_tokens: list[list[str]] = [_tokenize(c.text) for c in chunks]
        self._doc_lens: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avg_dl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        )
        self._doc_freqs: dict[str, int] = {}
        self._term_freqs: list[dict[str, int]] = []

        total_docs = len(self._doc_tokens)
        for toks in self._doc_tokens:
            tf_map: dict[str, int] = {}
            for tok in toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            self._term_freqs.append(tf_map)
            for unique_tok in tf_map:
                self._doc_freqs[unique_tok] = self._doc_freqs.get(unique_tok, 0) + 1

        self._idf: dict[str, float] = {}
        for term, df in self._doc_freqs.items():
            idf_val = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            self._idf[term] = max(0.0, idf_val)

    @classmethod
    def from_chunks_jsonl(
        cls,
        manifest_path: Path,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> 'BM25LexicalRetriever':
        path = Path(manifest_path)
        if not path.exists():
            logger.warning('bm25_manifest_missing', path=str(path))
            return cls(chunks=[], k1=k1, b=b)

        loaded_chunks: list[Chunk] = []
        with path.open('r', encoding='utf-8') as handle:
            for line_num, raw_line in enumerate(handle):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                source_name = str(
                    record.get('source_name') or record.get('source_pdf') or 'unknown.pdf'
                )
                doc_id = str(record.get('doc_id') or source_name)
                page_num = (
                    record.get('page')
                    if record.get('page') is not None
                    else record.get('page_number')
                )
                section_path = record.get('section_path')
                if not section_path and page_num is not None:
                    section_path = f'p.{page_num}'
                raw_text = (
                    record.get('text')
                    if record.get('text') is not None
                    else record.get('content', '')
                )
                chunk_id = str(
                    record.get('chunk_id')
                    or f'{source_name}:p{page_num or "na"}:c{record.get("chunk_index", line_num)}'
                )
                loaded_chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        text=str(raw_text or ''),
                        source_name=source_name,
                        section_path=section_path,
                        score=float(record.get('score') or 0.0),
                    )
                )

        logger.info('bm25_index_loaded', chunks=len(loaded_chunks), path=str(path))
        return cls(chunks=loaded_chunks, k1=k1, b=b)

    def _score_sync(self, query: str, top_k: int) -> list[Chunk]:
        if not self._chunks:
            return []
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        scored: list[tuple[float, int]] = []
        for idx, tf_map in enumerate(self._term_freqs):
            dl = self._doc_lens[idx]
            norm = self._k1 * (1.0 - self._b + self._b * (dl / max(self._avg_dl, 1.0)))
            score = 0.0
            for term in query_terms:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * ((tf * (self._k1 + 1.0)) / (tf + norm))
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[Chunk] = []
        for score, idx in scored[:top_k]:
            src = self._chunks[idx]
            results.append(
                Chunk(
                    chunk_id=src.chunk_id,
                    doc_id=src.doc_id or src.source_name or 'unknown.pdf',
                    text=src.text,
                    source_name=src.source_name,
                    section_path=src.section_path,
                    score=float(score),
                )
            )
        return results

    async def search(self, query: str, top_k: int = 8) -> list[Chunk]:
        return await asyncio.to_thread(self._score_sync, query, max(1, int(top_k)))


class FaissDenseRetriever:
    def __init__(self, indexer: PdfFaissIndexer) -> None:
        self._indexer = indexer

    def _search_sync(self, query: str, top_k: int) -> list[Chunk]:
        pdf_chunks = self._indexer.search_vectors(query=query, top_k=top_k)
        results: list[Chunk] = []
        for idx, item in enumerate(pdf_chunks):
            source_name = str(item.source_name or item.doc_id or 'unknown.pdf')
            doc_id = str(item.doc_id or source_name)
            section_path = item.section_path
            chunk_id = item.chunk_id or f'{source_name}:d{idx}'
            raw_score = float(item.score) if item.score is not None else 0.0
            sim_score = max(0.0, raw_score)
            results.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    text=str(item.text or ''),
                    source_name=source_name,
                    section_path=section_path,
                    score=sim_score,
                )
            )
        return results

    async def search(self, query: str, top_k: int = 8) -> list[Chunk]:
        return await asyncio.to_thread(self._search_sync, query, max(1, int(top_k)))


def build_lexical_retriever(manifest_path: Path | None = None) -> BM25LexicalRetriever:
    if manifest_path is not None:
        return BM25LexicalRetriever.from_chunks_jsonl(Path(manifest_path))
    indexer = build_indexer()
    return BM25LexicalRetriever.from_chunks_jsonl(indexer._chunks_file)


def build_dense_retriever(indexer: PdfFaissIndexer | None = None) -> FaissDenseRetriever:
    return FaissDenseRetriever(indexer=indexer or build_indexer())


class OpenAICompatibleStructuredClient:
    def __init__(
        self,
        api_key: str,
        chat_url: str = 'https://api.groq.com/openai/v1/chat/completions',
        models: list[str] | None = None,
        timeout: float = 35.0,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
    ) -> None:
        self._api_key = api_key.strip()
        self._chat_url = chat_url.strip()
        self._models = models or ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant']
        self._timeout = max(5.0, float(timeout))
        self._max_retries = max(1, int(max_retries))
        self._retry_base_delay = max(0.1, float(retry_base_delay))

    @classmethod
    def from_settings(cls) -> 'OpenAICompatibleStructuredClient':
        settings = get_settings()
        chat_url = str(
            getattr(settings, 'chat_url', None)
            or 'https://api.groq.com/openai/v1/chat/completions'
        ).strip()
        if 'api.groq.com' in chat_url:
            api_key = str(getattr(settings, 'groq_api_key', None) or '').strip()
        else:
            api_key = str(getattr(settings, 'jina_api_key', None) or '').strip()

        raw_models = str(
            getattr(settings, 'chat_models', None)
            or 'llama-3.3-70b-versatile,llama-3.1-8b-instant'
        )
        models = [m.strip() for m in raw_models.split(',') if m.strip()]
        return cls(api_key=api_key, chat_url=chat_url, models=models)

    def _post_chat_sync(self, payload_bytes: bytes) -> dict[str, Any]:
        ssl_context = ssl.create_default_context()
        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            req = Request(
                self._chat_url,
                data=payload_bytes,
                headers={
                    'Content-Type': 'application/json',
                    'Authorization': f'Bearer {self._api_key}',
                    'User-Agent': 'ai-sentinel-maritime/1.0',
                },
                method='POST',
            )
            try:
                with urlopen(req, timeout=self._timeout, context=ssl_context) as resp:
                    return json.loads(resp.read().decode('utf-8'))
            except HTTPError as exc:
                last_exc = exc
                # Fast fail on 429 so we jump to the next model immediately.
                retryable = exc.code in (408, 500, 502, 503, 504)
                logger.warning(
                    'structured_llm_http_error',
                    attempt=attempt,
                    max_retries=self._max_retries,
                    status_code=exc.code,
                    retryable=retryable,
                )
                if not retryable or attempt >= self._max_retries:
                    raise
            except Exception as exc:
                last_exc = exc
                is_ssl_eof = isinstance(exc, ssl.SSLEOFError) or (
                    isinstance(exc, URLError)
                    and isinstance(getattr(exc, 'reason', None), ssl.SSLEOFError)
                )
                is_transient = (
                    is_ssl_eof
                    or isinstance(exc, (TimeoutError, ConnectionResetError, OSError))
                    or (
                        isinstance(exc, URLError)
                        and isinstance(
                            getattr(exc, 'reason', None),
                            (TimeoutError, ConnectionResetError, OSError),
                        )
                    )
                )
                logger.warning(
                    'structured_llm_transport_retry',
                    attempt=attempt,
                    max_retries=self._max_retries,
                    is_ssl_eof=is_ssl_eof,
                    error=str(exc),
                )
                if not is_transient or attempt >= self._max_retries:
                    raise

            time.sleep(self._retry_base_delay * (2 ** (attempt - 1)))

        if last_exc is not None:
            raise last_exc
        return {}

    def _call_model_sync(self, model_name: str, system_prompt: str, user_prompt: str) -> str:
        if not self._api_key:
            raise SentinelRetrievalError('Missing API key for structured LLM client.')

        body: dict[str, Any] = {
            'model': model_name,
            'temperature': 0.0,
            'response_format': {'type': 'json_object'},
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ],
        }
        # gpt-oss models default to "medium" reasoning effort on Groq, adding
        # hidden reasoning tokens (~0.5-1.5s). Query planning is a simple task
        # so low effort is more than enough and makes vague/legal queries fast.
        if 'gpt-oss' in model_name.lower():
            body['reasoning_effort'] = 'low'

        payload = json.dumps(body).encode('utf-8')

        data = self._post_chat_sync(payload)
        choices = data.get('choices') or []
        if not choices:
            raise SentinelRetrievalError('Structured LLM response had no choices.')
        message = choices[0].get('message') or {}
        content = str(message.get('content') or '').strip()
        if not content:
            raise SentinelRetrievalError('Structured LLM response content was empty.')
        return content

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
    ) -> ModelT:
        schema_hint = json.dumps(response_model.model_json_schema())
        enriched_system = (
            f'{system_prompt}\n\n'
            f'Respond strictly with a single JSON object matching this schema:\n{schema_hint}'
        )
        last_err: Exception | None = None
        for model_name in self._models:
            try:
                raw_text = await asyncio.to_thread(
                    self._call_model_sync,
                    model_name,
                    enriched_system,
                    user_prompt,
                )
                payload = _extract_json_payload(raw_text)
                return response_model.model_validate(payload)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    'structured_llm_model_retry',
                    model=model_name,
                    error=str(exc),
                )
                continue

        raise SentinelRetrievalError(
            f'All structured LLM models failed: {last_err}'
        ) from last_err