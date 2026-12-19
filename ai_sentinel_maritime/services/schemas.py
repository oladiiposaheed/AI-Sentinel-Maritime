from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    '''Single conversation message in a text or voice session.'''

    role: Literal['user', 'assistant', 'system']
    content: str = Field(..., min_length=1)


class PdfSourceChunk(BaseModel):
    '''Retrieved passage and source metadata from an indexed document.'''

    content: str
    source_pdf: str
    page_number: int | None = None
    score: float | None = None


class TriageRequest(BaseModel):
    '''Payload for text chatbot and compliance queries.'''

    query: str = Field(..., min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    retrieval_method: str | None = None
    extra_context: dict[str, Any] | str | None = None


class TriageResponse(BaseModel):
    '''Grounded response returned to the text chatbot or voice agent.'''

    answer: str
    sources: list[PdfSourceChunk] = Field(default_factory=list)
    grounded_in_pdfs: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class VoiceTurnRequest(BaseModel):
    '''Payload for a conversational voice turn.'''

    room_name: str = Field(..., min_length=1)
    transcript: str = Field(..., min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    participant_identity: str | None = None
    voice_name: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class VoiceTurnResponse(BaseModel):
    '''Response returned for voice synthesis and display.'''

    reply_text: str
    sources: list[PdfSourceChunk] = Field(default_factory=list)
    voice_name: str | None = None
    audio: dict[str, Any] | None = None