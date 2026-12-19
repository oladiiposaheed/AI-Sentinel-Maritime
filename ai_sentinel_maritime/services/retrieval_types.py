from __future__ import annotations

from dataclasses import dataclass, field
from pydantic import BaseModel, Field


class SentinelRetrievalError(Exception):
    '''Raised when retrieval or structured query planning fails.'''


class QueryPlan(BaseModel):
    '''Structured query expansion plan for retrieval.'''

    queries: list[str] = Field(default_factory=list, max_length=3)


class RetrievalEvaluation(BaseModel):
    '''Evaluation of whether retrieved chunks satisfy the query.'''

    sufficient: bool = True
    reason: str = 'ok'
    missing_aspects: list[str] = Field(default_factory=list)
    follow_up_queries: list[str] = Field(default_factory=list, max_length=3)


class RetrievalAudit(BaseModel):
    '''Audit record for a retrieval run.'''

    queries_used: list[str] = Field(default_factory=list)
    evaluation: RetrievalEvaluation = Field(default_factory=RetrievalEvaluation)


@dataclass
class Chunk:
    '''Normalized chunk representation across lexical, dense, and fused retrievers.'''

    text: str
    source_name: str = 'unknown.pdf'
    doc_id: str = 'unknown.pdf'
    chunk_id: str | None = None
    section_path: str | None = None
    page: int | None = None
    score: float = 0.0