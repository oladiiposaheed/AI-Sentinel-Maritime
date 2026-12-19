from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import faiss
import numpy as np
from pypdf import PdfReader

from services.config import get_settings
from services.logger import get_logger
from services.retrieval_types import Chunk

logger = get_logger('nimasa.pdf_indexer')

__all__ = [
    'PdfFaissIndexer',
    'build_indexer',
]

_VALID_JINA_MODELS = {
    'jina-embeddings-v2-base-en',
    'jina-embeddings-v2-base-zh',
    'jina-embeddings-v2-base-de',
    'jina-embeddings-v2-base-es',
    'jina-embeddings-v2-base-code',
    'jina-embeddings-v3',
    'jina-embeddings-v4',
    'jina-embeddings-v5-text-nano',
    'jina-embeddings-v5-text-small',
    'jina-embeddings-v5-omni-small',
    'jina-embeddings-v5-omni-nano',
    'jina-code-embeddings-0.5b',
    'jina-code-embeddings-1.5b',
    'jina-clip-v1',
    'jina-clip-v2',
    'jina-colbert-v1-en',
    'jina-colbert-v2',
    'elser-v2',
}


def _normalize_jina_model(raw_model: str | None) -> str:
    '''Ensure an OpenAI model name is never sent to Jina embeddings.'''
    candidate = (raw_model or '').strip()
    if not candidate or candidate.startswith('text-embedding-'):
        return 'jina-embeddings-v3'
    if candidate not in _VALID_JINA_MODELS:
        return 'jina-embeddings-v3'
    return candidate


def _clean_text(text: str) -> str:
    '''Normalize whitespace and control characters in extracted PDF text.'''
    text = text.replace('\x00', ' ')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _split_text_windows(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    '''Split page text into overlapping character windows along word boundaries.'''
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    size = max(200, int(chunk_size))
    overlap = max(0, min(int(chunk_overlap), size // 2))
    step = max(1, size - overlap)

    windows: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(length, start + size)
        if end < length:
            split_at = cleaned.rfind(' ', start + (size // 2), end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            windows.append(piece)
        if end >= length:
            break
        start = max(start + 1, end - overlap) if end == length else start + step

    return windows


def _extract_page_from_section(section_path: str | None) -> int | None:
    '''Parse an integer page number from section_path (e.g. "p.12" or "Page 12").'''
    if not section_path:
        return None
    match = re.search(r'(?:p\.|page\s*)(\d+)', section_path, re.IGNORECASE)
    return int(match.group(1)) if match else None


class PdfFaissIndexer:
    '''Extracts PDF text, creates dense embeddings via HTTP API, and persists a FAISS index.'''

    def __init__(
        self,
        docs_dir: Path,
        index_path: Path,
        embedding_url: str,
        embedding_model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        batch_size: int = 12,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        batch_delay: float = 0.25,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.index_path = Path(index_path)
        self.embedding_url = embedding_url.strip()
        self.embedding_model = _normalize_jina_model(embedding_model)
        self.api_key = (api_key or '').strip()
        self.timeout = float(timeout)
        self.batch_size = max(1, int(batch_size))
        self.chunk_size = max(200, int(chunk_size))
        self.chunk_overlap = max(0, int(chunk_overlap))
        self.max_retries = max(1, int(max_retries))
        self.retry_base_delay = max(0.1, float(retry_base_delay))
        self.batch_delay = max(0.0, float(batch_delay))

        self._faiss_file = self.index_path / 'index.faiss'
        self._chunks_file = self.index_path / 'chunks.jsonl'
        self._index: faiss.Index | None = None
        self._chunks: list[Chunk] = []
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_max = 256
        self._query_cache_lock = threading.Lock()

    @property
    def index_exists(self) -> bool:
        '''Return True when both the FAISS index and chunks manifest exist on disk.'''
        return self._faiss_file.exists() and self._chunks_file.exists()

    def _build_headers(self) -> dict[str, str]:
        '''Build request headers for the embedding endpoint.'''
        headers: dict[str, str] = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
        }
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        return headers

    def _post_batch(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        max_retries: int | None = None,
        base_delay: float | None = None,
    ) -> dict[str, Any]:
        '''POST JSON payload with an explicit SSL context and exponential backoff on transient errors.'''
        retries = self.max_retries if max_retries is None else max(1, int(max_retries))
        delay_base = self.retry_base_delay if base_delay is None else max(0.1, float(base_delay))
        body = json.dumps(payload).encode('utf-8')
        ssl_context = ssl.create_default_context()
        last_exc: Exception | None = None

        for attempt in range(1, retries + 1):
            req = Request(url=url, data=body, headers=headers, method='POST')
            try:
                with urlopen(req, timeout=self.timeout, context=ssl_context) as resp:
                    raw_response = resp.read().decode('utf-8')
                    return json.loads(raw_response) if raw_response else {}
            except HTTPError as exc:
                last_exc = exc
                err_body = ''
                try:
                    err_body = exc.read().decode('utf-8', errors='replace')[:1000]
                except Exception:
                    err_body = '<unreadable>'
                is_retryable_http = exc.code in (408, 429, 500, 502, 503, 504)
                logger.warning(
                    'post_batch_http_error',
                    url=url,
                    model=payload.get('model'),
                    attempt=attempt,
                    max_retries=retries,
                    status_code=exc.code,
                    retryable=is_retryable_http,
                    response_body=err_body,
                )
                if not is_retryable_http or attempt >= retries:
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
                    'post_batch_retry',
                    url=url,
                    attempt=attempt,
                    max_retries=retries,
                    is_ssl_eof=is_ssl_eof,
                    is_transient=is_transient,
                    error=str(exc),
                )

                if not is_transient or attempt >= retries:
                    raise

            sleep_sec = delay_base * (2 ** (attempt - 1))
            time.sleep(sleep_sec)

        if last_exc is not None:
            raise last_exc
        return {}

    def _extract_embeddings_from_response(
        self,
        response_data: dict[str, Any],
        expected_count: int,
    ) -> list[list[float]]:
        '''Parse embedding vectors from OpenAI-compatible or Jina-style responses.'''
        raw_items = response_data.get('data')
        if not isinstance(raw_items, list):
            raw_items = response_data.get('embeddings')
        if not isinstance(raw_items, list):
            raise ValueError('Embedding response missing data/embeddings list.')

        vectors: list[list[float]] = []
        for item in raw_items:
            if isinstance(item, dict) and isinstance(item.get('embedding'), list):
                vectors.append([float(x) for x in item['embedding']])
            elif isinstance(item, list):
                vectors.append([float(x) for x in item])

        if len(vectors) != expected_count:
            raise ValueError(
                f'Expected {expected_count} embeddings, received {len(vectors)}.'
            )
        return vectors

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        '''Embed a list of strings in bounded batches and return a normalized float32 matrix.'''
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        active_model = _normalize_jina_model(self.embedding_model)
        self.embedding_model = active_model

        sanitized_texts = [t if (t and t.strip()) else ' ' for t in texts]
        headers = self._build_headers()
        all_vectors: list[list[float]] = []

        for start in range(0, len(sanitized_texts), self.batch_size):
            batch = sanitized_texts[start : start + self.batch_size]
            payload: dict[str, Any] = {
                'model': active_model,
                'input': batch,
            }
            resp = self._post_batch(
                url=self.embedding_url,
                payload=payload,
                headers=headers,
            )
            batch_vectors = self._extract_embeddings_from_response(
                response_data=resp,
                expected_count=len(batch),
            )
            all_vectors.extend(batch_vectors)
            if self.batch_delay > 0 and start + self.batch_size < len(sanitized_texts):
                time.sleep(self.batch_delay)

        matrix = np.asarray(all_vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(sanitized_texts):
            raise ValueError('Invalid embedding matrix shape.')

        faiss.normalize_L2(matrix)
        return matrix

    def _embed_single_query_cached(self, query: str) -> np.ndarray:
        '''Return cached L2-normalized query vector (1, dim) or embed and cache it.'''
        normalized_query = ' '.join((query or '').split()).lower()
        cache_key = f'{self.embedding_model}::{normalized_query}'
        with self._query_cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return cached.copy()

        vec = self.embed_texts([query])
        with self._query_cache_lock:
            self._query_cache[cache_key] = vec.copy()
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)
        return vec

    def extract_chunks_from_pdfs(self) -> list[Chunk]:
        '''Read all PDF files in docs_dir and build ordered Chunk records with section metadata.

        PDFs with identical content (same SHA-256) are skipped after the first
        occurrence, so renamed copies of the same Act don't fragment the
        retrieval pool across duplicate chunks.
        '''
        if not self.docs_dir.exists():
            logger.warning('docs_dir_missing', docs_dir=str(self.docs_dir))
            return []

        pdf_files = sorted(self.docs_dir.glob('*.pdf'))
        chunks: list[Chunk] = []
        seen_hashes: dict[str, str] = {}

        for pdf_path in pdf_files:
            source_name = pdf_path.name

            # Content-hash dedup: skip byte-identical PDFs so a renamed copy of
            # the same Act (e.g. Cabotage-Act.pdf vs COASTAL_AND_INLAND_...pdf)
            # doesn't compete with itself for the rerank pool.
            try:
                content_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
            except Exception as exc:
                logger.warning('pdf_hash_failed', file=source_name, error=str(exc))
                continue

            if content_hash in seen_hashes:
                logger.info(
                    'pdf_duplicate_skipped',
                    file=source_name,
                    duplicate_of=seen_hashes[content_hash],
                )
                continue
            seen_hashes[content_hash] = source_name

            try:
                reader = PdfReader(str(pdf_path))
            except Exception as exc:
                logger.warning('pdf_read_failed', file=source_name, error=str(exc))
                continue

            for page_idx, page in enumerate(reader.pages, start=1):
                try:
                    raw_text = page.extract_text() or ''
                except Exception as exc:
                    logger.warning(
                        'pdf_page_extract_failed',
                        file=source_name,
                        page=page_idx,
                        error=str(exc),
                    )
                    continue

                windows = _split_text_windows(
                    text=raw_text,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                for win_idx, window_text in enumerate(windows):
                    chunk_id = f'{source_name}:p{page_idx}:c{win_idx}'
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            doc_id=source_name,
                            text=window_text,
                            source_name=source_name,
                            section_path=f'p.{page_idx}',
                            score=0.0,
                        )
                    )

        logger.info(
            'pdf_chunks_extracted',
            pdf_count=len(pdf_files),
            unique_pdfs=len(seen_hashes),
            chunk_count=len(chunks),
        )
        return chunks

    def save_manifest(self, chunks: list[Chunk]) -> None:
        '''Write chunks to chunks.jsonl in index_path.'''
        self.index_path.mkdir(parents=True, exist_ok=True)
        with self._chunks_file.open('w', encoding='utf-8') as handle:
            for chunk in chunks:
                resolved_source = chunk.source_name or chunk.doc_id
                page_num = _extract_page_from_section(chunk.section_path)
                record = {
                    'chunk_id': chunk.chunk_id,
                    'doc_id': chunk.doc_id or resolved_source,
                    'text': chunk.text,
                    'source_name': resolved_source,
                    'page': page_num,
                    'section_path': chunk.section_path,
                    'score': chunk.score,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')

    def load_manifest(self) -> list[Chunk]:
        '''Load Chunk objects from chunks.jsonl.'''
        if not self._chunks_file.exists():
            return []

        loaded: list[Chunk] = []
        with self._chunks_file.open('r', encoding='utf-8') as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                item = json.loads(raw)
                source_name = item.get('source_name') or item.get('source_pdf')
                doc_id = str(item.get('doc_id') or source_name or 'unknown.pdf')
                page_num = (
                    item.get('page')
                    if item.get('page') is not None
                    else item.get('page_number')
                )
                section_path = item.get('section_path')
                if not section_path and page_num is not None:
                    section_path = f'p.{page_num}'
                loaded.append(
                    Chunk(
                        chunk_id=str(item.get('chunk_id', '')),
                        doc_id=doc_id,
                        text=str(item.get('text') or item.get('content') or ''),
                        source_name=str(source_name) if source_name else None,
                        section_path=section_path,
                        score=float(item.get('score') or 0.0),
                    )
                )
        return loaded

    def build_and_save_index(self, force: bool = False) -> faiss.Index:
        '''Build and persist the FAISS index and chunks manifest from docs_dir.'''
        if self.index_exists and not force:
            return self.load_index()

        chunks = self.extract_chunks_from_pdfs()
        if not chunks:
            raise RuntimeError(f'No PDF chunks extracted from {self.docs_dir}.')

        embeddings = self.embed_texts([c.text for c in chunks])
        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._faiss_file))
        self.save_manifest(chunks)

        self._index = index
        self._chunks = chunks
        logger.info(
            'faiss_index_built',
            index_file=str(self._faiss_file),
            chunks_file=str(self._chunks_file),
            vectors=index.ntotal,
            dim=dim,
        )
        return index

    def load_index(self) -> faiss.Index:
        '''Load and cache the FAISS index and chunks manifest from disk.'''
        if self._index is not None and self._chunks:
            return self._index
        if not self.index_exists:
            raise FileNotFoundError(
                f'FAISS index or chunks manifest not found in {self.index_path}.'
            )
        self._index = faiss.read_index(str(self._faiss_file))
        self._chunks = self.load_manifest()
        return self._index

    def search_vectors(self, query: str, top_k: int = 8) -> list[Chunk]:
        '''Embed a single query string and search the loaded FAISS index.'''
        index = self.load_index()
        if not self._chunks or index.ntotal == 0:
            return []

        q_vec = self._embed_single_query_cached(query)
        k = max(1, min(int(top_k), int(index.ntotal)))
        scores, indices = index.search(q_vec, k)

        results: list[Chunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            base = self._chunks[idx]
            results.append(
                Chunk(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    text=base.text,
                    source_name=base.source_name,
                    section_path=base.section_path,
                    score=float(score),
                )
            )
        return results


def _read_str(settings: Any, attr: str, default: str) -> str:
    '''Safely read a string attribute from settings.'''
    val = getattr(settings, attr, None)
    if val is None or str(val).strip() == '':
        return default
    return str(val).strip()


def _read_int(settings: Any, attr: str, default: int, minimum: int = 1) -> int:
    '''Safely read an integer setting with a minimum bound.'''
    val = getattr(settings, attr, None)
    if val is None or str(val).strip() == '':
        return default
    return max(minimum, int(val))


def _read_float(settings: Any, attr: str, default: float, minimum: float = 0.0) -> float:
    '''Safely read a float setting with a minimum bound.'''
    val = getattr(settings, attr, None)
    if val is None or str(val).strip() == '':
        return default
    return max(minimum, float(val))


def _resolve_against_base(raw_path: str, base_dir: Path) -> Path:
    '''Resolve a possibly-relative path against the project root.

    This mirrors the resolution done by ``api.routes._resolve_index_dir`` so
    the index builder and the health check always agree on the same location
    regardless of what directory the server was launched from (``ai_sentinel_maritime``
    vs ``compliance_core`` vs anywhere else).
    '''
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate


def build_indexer() -> PdfFaissIndexer:
    '''Construct a PdfFaissIndexer instance from application settings.'''
    settings = get_settings()
    base_dir = Path(__file__).resolve().parent.parent  # ai_sentinel_maritime/

    docs_dir = _resolve_against_base(
        _read_str(settings, 'docs_dir', str(base_dir / 'data' / 'docs')),
        base_dir,
    )

    # Prefer `faiss_index_path` (defined in Settings), then `index_path`
    # (legacy/back-compat), then the conventional default location. This keeps
    # the index builder path aligned with routes.py's compliance_health check,
    # which also reads `faiss_index_path`.
    resolved_index_raw = (
        _read_str(settings, 'faiss_index_path', '')
        or _read_str(settings, 'index_path', '')
        or str(base_dir / 'data' / 'faiss_index')
    )
    index_path = _resolve_against_base(resolved_index_raw, base_dir)

    embedding_url = _read_str(
        settings,
        'embedding_api_url',
        _read_str(settings, 'embedding_url', 'https://api.jina.ai/v1/embeddings'),
    )
    raw_model = (
        _read_str(settings, 'embedding_model', '')
        or _read_str(settings, 'jina_embedding_model', '')
        or _read_str(settings, 'dense_embedding_model', '')
        or os.getenv('EMBEDDING_MODEL', '')
        or 'jina-embeddings-v3'
    )
    embedding_model = _normalize_jina_model(raw_model)

    api_key = (
        _read_str(settings, 'embedding_api_key', '')
        or _read_str(settings, 'jina_api_key', '')
        or os.getenv('JINA_API_KEY', '')
        or os.getenv('EMBEDDING_API_KEY', '')
    )

    return PdfFaissIndexer(
        docs_dir=docs_dir,
        index_path=index_path,
        embedding_url=embedding_url,
        embedding_model=embedding_model,
        api_key=api_key,
        timeout=_read_float(settings, 'embedding_timeout', 60.0, minimum=5.0),
        batch_size=_read_int(settings, 'embedding_batch_size', 12, minimum=1),
        chunk_size=_read_int(settings, 'chunk_size', 1000, minimum=200),
        chunk_overlap=_read_int(settings, 'chunk_overlap', 150, minimum=0),
        max_retries=_read_int(settings, 'embedding_max_retries', 3, minimum=1),
        retry_base_delay=_read_float(settings, 'embedding_retry_base_delay', 1.0, minimum=0.1),
        batch_delay=_read_float(settings, 'embedding_batch_delay', 0.25, minimum=0.0),
    )