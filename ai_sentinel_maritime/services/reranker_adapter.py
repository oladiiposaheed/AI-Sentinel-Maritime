from __future__ import annotations

import json
import ssl
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from services.config import get_settings
from services.logger import get_logger
from services.retrieval_types import Chunk

logger = get_logger('nimasa.reranker_adapter')

__all__ = ['JinaReranker', 'build_reranker']

JINA_RERANK_URL = 'https://api.jina.ai/v1/rerank'


class JinaReranker:
    '''Cross-encoder reranker via Jina's /v1/rerank endpoint.

    Takes a query + candidate chunks and returns chunks reordered by
    semantic relevance (full query vs full chunk, not token overlap). This
    is what fixes synonym drift ("penalties" -> "liable/fine/forfeiture")
    without hardcoded keyword hints.
    '''

    def __init__(
        self,
        api_key: str,
        model: str = 'jina-reranker-v2-base-multilingual',
        timeout: float = 8.0,
    ) -> None:
        self.api_key = (api_key or '').strip()
        self.model = (model or 'jina-reranker-v2-base-multilingual').strip()
        self.timeout = float(timeout)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode('utf-8')
        req = Request(
            JINA_RERANK_URL,
            data=body,
            headers={
                'Content-Type': 'application/json',
                'Accept': 'application/json',
                'Authorization': f'Bearer {self.api_key}',
                'User-Agent': 'ai-sentinel-maritime/1.0',
            },
            method='POST',
        )
        with urlopen(req, timeout=self.timeout, context=ssl.create_default_context()) as resp:
            raw = resp.read().decode('utf-8')
        return json.loads(raw) if raw else {}

    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        '''Return top_n chunks reordered by semantic relevance to query.

        Falls back to input order if the reranker service fails so the
        pipeline never regresses to zero results because of a reranker outage.
        '''
        if not chunks:
            return []
        if not self.api_key:
            return chunks[:top_n]

        # Truncate each chunk so the request stays under Jina's size cap.
        docs = [(c.text or '')[:2000] for c in chunks]
        try:
            response = self._post({
                'model': self.model,
                'query': query,
                'documents': docs,
                'top_n': min(int(top_n), len(docs)),
            })
        except (HTTPError, URLError, TimeoutError, Exception) as exc:
            logger.warning('rerank_failed_fallback', error=str(exc))
            return chunks[:top_n]

        results = response.get('results') or response.get('data') or []
        if not isinstance(results, list) or not results:
            logger.warning('rerank_empty_response')
            return chunks[:top_n]

        reordered: list[Chunk] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            idx = item.get('index')
            if not isinstance(idx, int) or idx < 0 or idx >= len(chunks):
                continue
            base = chunks[idx]
            score = item.get('relevance_score') or item.get('score') or base.score
            reordered.append(
                Chunk(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    text=base.text,
                    source_name=base.source_name,
                    section_path=base.section_path,
                    score=float(score),
                )
            )
        return reordered[:top_n] if reordered else chunks[:top_n]


def build_reranker() -> JinaReranker | None:
    '''Build a JinaReranker from settings, or None when no API key is set.'''
    settings = get_settings()
    api_key = (settings.jina_api_key or '').strip()
    if not api_key:
        logger.info('reranker_disabled_no_jina_key')
        return None
    return JinaReranker(
        api_key=api_key,
        model=(settings.jina_rerank_model or 'jina-reranker-v2-base-multilingual').strip(),
        timeout=8.0,
    )