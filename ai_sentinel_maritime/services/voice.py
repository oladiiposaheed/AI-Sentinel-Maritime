import base64
import json
import os
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
from dotenv import load_dotenv
from services.config import get_settings
from services.logger import get_logger

load_dotenv('.env', override=False)
logger = get_logger(__name__)

DEEPGRAM_LISTEN_URL = 'https://api.deepgram.com/v1/listen'
DEEPGRAM_SPEAK_URL = 'https://api.deepgram.com/v1/speak'
GROQ_TRANSCRIPTIONS_URL = 'https://api.groq.com/openai/v1/audio/transcriptions'

DEFAULT_DEEPGRAM_STT_MODEL = 'nova-3'
DEFAULT_DEEPGRAM_TTS_VOICE = 'aura-asteria-en'
DEFAULT_GROQ_STT_MODEL = 'whisper-large-v3-turbo'


def _get_config_value(attr_name: str, env_key: str, default: str = '') -> str:
    '''Resolve a setting from app settings first, then environment variables.'''
    try:
        settings = get_settings()
        val = getattr(settings, attr_name, None)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception as exc:
        logger.debug('voice_settings_lookup_skipped', attr=attr_name, error=str(exc))

    env_val = os.getenv(env_key, '').strip()
    return env_val if env_val else default


def _infer_audio_extension(mime_type: str) -> str:
    '''Map common audio MIME types to file extensions for multipart uploads.'''
    normalized = (mime_type or '').lower()
    if 'wav' in normalized:
        return 'wav'
    if 'mpeg' in normalized or 'mp3' in normalized:
        return 'mp3'
    if 'ogg' in normalized:
        return 'ogg'
    if 'mp4' in normalized or 'm4a' in normalized:
        return 'm4a'
    return 'webm'


def _transcribe_with_deepgram(
    audio_bytes: bytes,
    api_key: str,
    mime_type: str,
    model: str = DEFAULT_DEEPGRAM_STT_MODEL,
) -> dict[str, Any]:
    '''Transcribe raw audio bytes via Deepgram pre-recorded STT.'''
    query = urllib.parse.urlencode({
        'model': model,
        'smart_format': 'true',
        'punctuate': 'true',
    })
    request = urllib.request.Request(
        f'{DEEPGRAM_LISTEN_URL}?{query}',
        data=audio_bytes,
        headers={
            'Authorization': f'Token {api_key}',
            'Content-Type': mime_type or 'audio/webm',
            'User-Agent': 'ai-sentinel-maritime/1.0',
        },
        method='POST',
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode('utf-8'))

    channels = payload.get('results', {}).get('channels', [])
    alternatives = channels[0].get('alternatives', []) if channels else []
    best = alternatives[0] if alternatives else {}
    transcript = str(best.get('transcript') or '').strip()
    confidence = best.get('confidence')

    return {
        'transcript': transcript,
        'confidence': confidence,
        'provider': 'deepgram',
        'model': model,
    }


def _transcribe_with_groq_whisper(
    audio_bytes: bytes,
    api_key: str,
    mime_type: str,
    model: str = DEFAULT_GROQ_STT_MODEL,
) -> dict[str, Any]:
    '''Transcribe raw audio bytes via Groq Whisper audio transcriptions API.'''
    boundary = '----AiSentinelMaritimeBoundary7MA4YWxkTrZu0gW'
    clean_mime = mime_type or 'audio/webm'
    extension = _infer_audio_extension(clean_mime)

    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="file"; filename="voice_query.{extension}"\r\n'
        f'Content-Type: {clean_mime}\r\n\r\n'
    ).encode('utf-8') + audio_bytes + (
        f'\r\n--{boundary}\r\n'
        'Content-Disposition: form-data; name="model"\r\n\r\n'
        f'{model}\r\n'
        f'--{boundary}--\r\n'
    ).encode('utf-8')

    request = urllib.request.Request(
        GROQ_TRANSCRIPTIONS_URL,
        data=body,
        headers={
            'Authorization': f'Bearer {api_key}',
            'Content-Type': f'multipart/form-data; boundary={boundary}',
            'User-Agent': 'ai-sentinel-maritime/1.0',
        },
        method='POST',
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode('utf-8'))

    transcript = str(payload.get('text') or '').strip()
    return {
        'transcript': transcript,
        'confidence': None,
        'provider': 'groq',
        'model': model,
    }


def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = 'audio/webm',
    deepgram_model: str = DEFAULT_DEEPGRAM_STT_MODEL,
    groq_model: str = DEFAULT_GROQ_STT_MODEL,
) -> dict[str, Any]:
    '''Transcribe audio using Deepgram first, falling back to Groq Whisper if needed.'''
    if not audio_bytes:
        raise ValueError('Audio payload is empty.')

    deepgram_key = _get_config_value('deepgram_api_key', 'DEEPGRAM_API_KEY')
    groq_key = _get_config_value('groq_api_key', 'GROQ_API_KEY')

    if deepgram_key:
        try:
            result = _transcribe_with_deepgram(
                audio_bytes=audio_bytes,
                api_key=deepgram_key,
                mime_type=mime_type,
                model=deepgram_model,
            )
            if result['transcript']:
                logger.info(
                    'voice_stt_completed',
                    provider='deepgram',
                    model=deepgram_model,
                    chars=len(result['transcript']),
                )
                return result
            logger.warning('voice_deepgram_empty_transcript', model=deepgram_model)
        except Exception as exc:
            logger.warning('voice_deepgram_stt_fallback', error=str(exc))

    if not groq_key:
        raise RuntimeError(
            'No STT provider succeeded: set DEEPGRAM_API_KEY or GROQ_API_KEY in .env.'
        )

    try:
        result = _transcribe_with_groq_whisper(
            audio_bytes=audio_bytes,
            api_key=groq_key,
            mime_type=mime_type,
            model=groq_model,
        )
        logger.info(
            'voice_stt_completed',
            provider='groq',
            model=groq_model,
            chars=len(result['transcript']),
        )
        return result
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        logger.error('voice_groq_stt_failed', status=exc.code, detail=detail)
        raise RuntimeError(f'Groq STT failed ({exc.code}): {detail}') from exc


def _normalize_spoken_text(text: str, max_chars: int = 1500) -> str:
    '''Normalize whitespace and strip markdown symbols so TTS reads cleanly.'''
    cleaned = text.replace('*', ' ').replace('#', ' ').replace('`', ' ')
    collapsed = ' '.join(cleaned.split()).strip()
    return collapsed[:max_chars]


def synthesize_speech(
    text: str,
    voice: str = DEFAULT_DEEPGRAM_TTS_VOICE,
    encoding: str = 'mp3',
) -> dict[str, Any]:
    '''Synthesize speech via Deepgram TTS, or return client fallback metadata if unconfigured.'''
    spoken_text = _normalize_spoken_text(text)
    if not spoken_text:
        raise ValueError('Cannot synthesize empty text.')

    deepgram_key = _get_config_value('deepgram_api_key', 'DEEPGRAM_API_KEY')
    if not deepgram_key:
        logger.info('voice_tts_browser_fallback', chars=len(spoken_text))
        return {
            'provider': 'browser_speech_synthesis',
            'model': None,
            'mime_type': None,
            'audio_base64': None,
            'text': spoken_text,
        }

    query = urllib.parse.urlencode({'model': voice, 'encoding': encoding})
    request = urllib.request.Request(
        f'{DEEPGRAM_SPEAK_URL}?{query}',
        data=json.dumps({'text': spoken_text}).encode('utf-8'),
        headers={
            'Authorization': f'Token {deepgram_key}',
            'Content-Type': 'application/json',
            'User-Agent': 'ai-sentinel-maritime/1.0',
        },
        method='POST',
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            audio_bytes = response.read()
        mime_type = 'audio/mpeg' if encoding == 'mp3' else f'audio/{encoding}'
        logger.info(
            'voice_tts_completed',
            provider='deepgram',
            model=voice,
            bytes_len=len(audio_bytes),
        )
        return {
            'provider': 'deepgram',
            'model': voice,
            'mime_type': mime_type,
            'audio_base64': base64.b64encode(audio_bytes).decode('ascii'),
            'text': spoken_text,
        }
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        logger.warning('voice_deepgram_tts_fallback', status=exc.code, detail=detail)
        return {
            'provider': 'browser_speech_synthesis',
            'model': None,
            'mime_type': None,
            'audio_base64': None,
            'text': spoken_text,
        }


def get_livekit_voice_config() -> dict[str, Any]:
    '''Return LiveKit room connection settings for real-time hands-free sessions.'''
    url = _get_config_value('livekit_url', 'LIVEKIT_URL')
    api_key = _get_config_value('livekit_api_key', 'LIVEKIT_API_KEY')
    api_secret = _get_config_value('livekit_api_secret', 'LIVEKIT_API_SECRET')
    return {
        'configured': bool(url and api_key and api_secret),
        'url': url,
        'has_api_key': bool(api_key),
        'has_api_secret': bool(api_secret),
    }