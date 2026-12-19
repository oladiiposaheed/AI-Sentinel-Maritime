import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from services.config import get_settings

# Anchor .env lookup to ai_sentinel_maritime root without clobbering shell overrides
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / '.env', override=False)


def get_google_api_key() -> str:
    '''Return GOOGLE_API_KEY from settings/environment or raise a clear runtime error.'''
    # Read from cached settings first, then fall back to os.environ
    settings = get_settings()
    api_key = (settings.google_api_key or os.getenv('GOOGLE_API_KEY') or '').strip()
    if not api_key:
        raise RuntimeError(
            f'GOOGLE_API_KEY is missing in environment or {PROJECT_ROOT / ".env"}'
        )
    return api_key


def build_embeddings(model_name: str | None = None) -> GoogleGenerativeAIEmbeddings:
    '''Create a Gemini embeddings client for vector indexing and retrieval.'''
    # Resolve embedding model name from explicit arg, settings, or default
    settings = get_settings()
    resolved_model = (
        model_name
        or settings.gemini_embedding_model
        or settings.embedding_model
        or 'gemini-embedding-001'
    ).strip()
    return GoogleGenerativeAIEmbeddings(
        model=resolved_model,
        google_api_key=get_google_api_key(),
    )


def build_chat_llm(model_name: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    '''Create a Gemini chat client for grounded maritime compliance answers.'''
    # Resolve chat model name from explicit arg, settings, or default
    settings = get_settings()
    resolved_model = (
        model_name
        or settings.gemini_chat_model
        or settings.llm_model
        or 'gemini-2.5-flash'
    ).strip()
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=temperature,
        google_api_key=get_google_api_key(),
    )