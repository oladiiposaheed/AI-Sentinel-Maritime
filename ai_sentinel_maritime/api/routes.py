from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

from ninja import File, Form, NinjaAPI, Schema
from ninja.files import UploadedFile
from pydantic import Field

from services.config import get_settings
from services.logger import get_logger
from services.rag_chain import MaritimeRagChain, build_rag_chain
from services.schemas import ChatTurn, PdfSourceChunk, VoiceTurnRequest, VoiceTurnResponse
from services.voice import (
    DEFAULT_DEEPGRAM_TTS_VOICE,
    get_livekit_voice_config,
    synthesize_speech,
    transcribe_audio,
)

logger = get_logger(__name__)
api = NinjaAPI(urls_namespace='compliance_api')


class ComplianceQueryIn(Schema):
    '''Incoming text chatbot / compliance query payload.'''

    question: str | None = Field(default=None)
    query: str | None = Field(default=None)
    history: list[ChatTurn] = Field(default_factory=list)
    session_id: str | None = Field(default=None)
    top_k: int | None = Field(default=None, ge=1, le=20)
    method: str | None = Field(default=None)
    extra_context: dict[str, Any] | str | None = Field(default=None)


class ComplianceQueryOut(Schema):
    '''Outgoing grounded answer and source metadata.'''

    answer: str
    grounded: bool
    citations: list[dict[str, Any]] = Field(default_factory=list)
    chunks: list[PdfSourceChunk] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    coverage_complete: bool = True
    retrieval_attempts: int = 0
    retrieved_chunks: int = 0
    session_id: str | None = None


class ComplianceHealthOut(Schema):
    '''Health status for the compliance and voice service.'''

    status: str
    service: str
    port: int
    index_exists: bool


class VoiceSpeakIn(Schema):
    '''Incoming text-to-speech synthesis request.'''

    text: str = Field(..., min_length=1)
    voice: str = Field(default=DEFAULT_DEEPGRAM_TTS_VOICE)
    encoding: str = Field(default='mp3')


class VoiceSpeakOut(Schema):
    '''Speech synthesis response.'''

    provider: str
    model: str | None = None
    mime_type: str | None = None
    audio_base64: str | None = None
    text: str


class VoiceTranscribeOut(Schema):
    '''Speech-to-text transcription response.'''

    transcript: str
    confidence: float | None = None
    provider: str
    model: str


class VoiceConfigOut(Schema):
    '''LiveKit and voice configuration readiness.'''

    livekit_configured: bool
    livekit_url: str


@lru_cache(maxsize=1)
def _get_rag_chain() -> MaritimeRagChain:
    return build_rag_chain()


def _resolve_index_dir() -> Path:
    project_root = Path(__file__).resolve().parent.parent
    app_settings = get_settings()
    raw_path = (
        os.getenv('FAISS_INDEX_PATH')
        or os.getenv('INDEX_PATH')
        or str(app_settings.faiss_index_path or '')
    ).strip()
    if not raw_path:
        raise RuntimeError('FAISS index path is not configured.')
    index_dir = Path(raw_path)
    if not index_dir.is_absolute():
        index_dir = project_root / index_dir
    return index_dir


def _resolve_service_meta(request: Any) -> tuple[str, int]:
    app_settings = get_settings()
    project_root = Path(__file__).resolve().parent.parent
    service_name = (
        os.getenv('SERVICE_NAME')
        or str(app_settings.service_name or '')
        or project_root.name
    ).strip()
    raw_port = (
        os.getenv('COMPLIANCE_PORT')
        or os.getenv('SERVICE_PORT')
        or os.getenv('PORT')
        or (str(app_settings.compliance_port) if app_settings.compliance_port is not None else '')
    ).strip()
    resolved_port = int(raw_port) if raw_port else int(request.get_port())
    return service_name, resolved_port


@api.get('/compliance/health', response=ComplianceHealthOut)
def compliance_health(request: Any) -> dict[str, Any]:
    '''Return service health and whether the vector index exists.'''
    service_name, service_port = _resolve_service_meta(request)
    index_exists = (_resolve_index_dir() / 'index.faiss').exists()
    return {
        'status': 'ok',
        'service': service_name,
        'port': service_port,
        'index_exists': index_exists,
    }


@api.post('/compliance/query', response=ComplianceQueryOut)
def compliance_query(request: Any, payload: ComplianceQueryIn) -> dict[str, Any]:
    '''Answer a text chatbot query using grounded retrieval and conversation history.'''
    prompt_text = (payload.question or payload.query or '').strip()
    if not prompt_text:
        return {
            'answer': 'Please enter a question to query the knowledge base.',
            'grounded': False,
            'citations': [],
            'chunks': [],
            'missing_aspects': [],
            'coverage_complete': True,
            'retrieval_attempts': 0,
            'retrieved_chunks': 0,
            'session_id': payload.session_id,
        }

    logger.info(
        'text_chat_query',
        session_id=payload.session_id,
        top_k=payload.top_k,
        method=payload.method,
        history_turns=len(payload.history),
    )

    chain = _get_rag_chain()
    result = chain.answer(
        query=prompt_text,
        top_k=payload.top_k,
        method=payload.method,
        extra_context=payload.extra_context,
        history=payload.history,
    )
    chunks = result.get('chunks') or []
    return {
        'answer': result.get('answer') or '',
        'grounded': bool(result.get('grounded', True)),
        'citations': result.get('citations') or [],
        'chunks': chunks,
        'missing_aspects': result.get('missing_aspects') or [],
        'coverage_complete': bool(result.get('coverage_complete', True)),
        'retrieval_attempts': int(result.get('retrieval_attempts') or 0),
        'retrieved_chunks': len(chunks),
        'session_id': payload.session_id,
    }


@api.get('/voice/config', response=VoiceConfigOut)
def voice_config(request: Any) -> dict[str, Any]:
    '''Return LiveKit room readiness for voice sessions.'''
    cfg = get_livekit_voice_config()
    return {
        'livekit_configured': bool(cfg.get('configured')),
        'livekit_url': str(cfg.get('url') or ''),
    }


@api.post('/voice/transcribe', response=VoiceTranscribeOut)
def voice_transcribe(
    request: Any,
    file: UploadedFile = File(...),
    mime_type: str = Form('audio/webm'),
) -> dict[str, Any]:
    '''Transcribe uploaded speech audio via Deepgram or Groq Whisper.'''
    audio_bytes = file.read()
    resolved_mime = file.content_type or mime_type or 'audio/webm'
    return transcribe_audio(audio_bytes=audio_bytes, mime_type=resolved_mime)


@api.post('/voice/speak', response=VoiceSpeakOut)
def voice_speak(request: Any, payload: VoiceSpeakIn) -> dict[str, Any]:
    '''Synthesize spoken audio for a text response.'''
    return synthesize_speech(
        text=payload.text,
        voice=payload.voice,
        encoding=payload.encoding,
    )


@api.post('/voice/turn', response=VoiceTurnResponse)
def voice_turn(request: Any, payload: VoiceTurnRequest) -> dict[str, Any]:
    '''Generate a grounded answer for a spoken transcript.

    Deepgram TTS is opt-in: only run when the caller explicitly supplies
    `voice_name`. The browser VoiceAgentView speaks the reply with
    `speechSynthesis` (via speakAtNormalRate) and ignores `audio`, so
    synthesizing here by default only added ~0.5-1s of latency per turn.
    '''
    chain = _get_rag_chain()
    extra_ctx = {'room_name': payload.room_name}
    if payload.participant_identity:
        extra_ctx['participant_identity'] = payload.participant_identity

    result = chain.answer(
        query=payload.transcript,
        top_k=payload.top_k,
        extra_context=extra_ctx,
        history=payload.history,
    )
    reply_text = str(result.get('answer') or '').strip()
    tts_voice = (payload.voice_name or DEFAULT_DEEPGRAM_TTS_VOICE).strip()

    audio_payload = (
        synthesize_speech(text=reply_text, voice=tts_voice)
        if reply_text and payload.voice_name
        else None
    )

    return {
        'reply_text': reply_text,
        'sources': result.get('chunks') or [],
        'voice_name': tts_voice,
        'audio': audio_payload,
    }