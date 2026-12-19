from functools import lru_cache
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchor project root to ai_sentinel_maritime regardless of current working directory
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / '.env'

# Load .env once without overriding explicit shell or environment variables
load_dotenv(ENV_FILE, override=False)


class Settings(BaseSettings):
    '''Application configuration for maritime detection, indexing, retrieval, and RAG.'''

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding='utf-8',
        extra='ignore',
    )

    # Service and runtime metadata
    service_name: str = Field(default='ai_sentinel_maritime', alias='SERVICE_NAME')
    compliance_port: int | None = Field(default=None, alias='COMPLIANCE_PORT')
    log_level: str = Field(default='INFO', alias='LOG_LEVEL')

    # Gemini API and model settings (used by google_client.py)
    google_api_key: str = Field(default='', alias='GOOGLE_API_KEY')
    gemini_chat_model: str = Field(default='gemini-2.5-flash', alias='GEMINI_CHAT_MODEL')
    gemini_embedding_model: str = Field(default='gemini-embedding-001', alias='GEMINI_EMBEDDING_MODEL')
    llm_model: str = Field(default='gemini-2.5-flash', alias='LLM_MODEL')
    embedding_model: str = Field(default='gemini-embedding-001', alias='EMBEDDING_MODEL')

    # Jina embeddings and reranker settings (used by pdf_indexer.py and retrieval.py)
    jina_api_key: str = Field(default='', alias='JINA_API_KEY')
    jina_embedding_model: str = Field(default='jina-embeddings-v3', alias='JINA_EMBEDDING_MODEL')
    jina_rerank_model: str = Field(
        default='jina-reranker-v2-base-multilingual',
        alias='JINA_RERANK_MODEL',
    )

    # Chat completion endpoint and fallback model candidates (used by rag_chain.py)
    groq_api_key: str = Field(default='', alias='GROQ_API_KEY')
    chat_url: str = Field(
        default='https://api.groq.com/openai/v1/chat/completions',
        alias='CHAT_URL',
    )
    chat_models: str = Field(
        default='openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3-32b',
        alias='CHAT_MODELS',
    )
    llm_temperature: float = Field(default=0.1, alias='LLM_TEMPERATURE')
    enable_context_verification: bool = Field(
        default=False,
        alias='ENABLE_CONTEXT_VERIFICATION',
    )

    # Document paths and chunking settings
    docs_dir: Path = Field(default=BASE_DIR / 'data' / 'docs', alias='DOCS_DIR')
    faiss_index_path: Path = Field(default=BASE_DIR / 'data' / 'faiss_index', alias='FAISS_INDEX_PATH')
    chunk_size: int = Field(default=1000, alias='CHUNK_SIZE')
    chunk_overlap: int = Field(default=150, alias='CHUNK_OVERLAP')

    # Batch pacing and retry controls for PDF ingestion
    embedding_batch_size: int = Field(default=24, alias='EMBEDDING_BATCH_SIZE')
    embedding_batch_delay: float = Field(default=2.0, alias='EMBEDDING_BATCH_DELAY')
    request_timeout: float = Field(default=60.0, alias='REQUEST_TIMEOUT')
    max_retries: int = Field(default=5, alias='MAX_RETRIES')

    # Retrieval strategy settings across FAISS, BM25, and reranking
    retrieval_method: str = Field(default='hybrid_reranked', alias='RETRIEVAL_METHOD')
    retrieval_top_k: int = Field(default=5, alias='RETRIEVAL_TOP_K')
    top_k: int = Field(default=5, alias='TOP_K')
    retrieval_fetch_k: int = Field(default=20, alias='RETRIEVAL_FETCH_K')
    retrieval_threshold: float = Field(default=1.2, alias='RETRIEVAL_THRESHOLD')

    # Optional LiveKit credentials for voice agent integration
    livekit_url: str = Field(default='', alias='LIVEKIT_URL')
    livekit_api_key: str = Field(default='', alias='LIVEKIT_API_KEY')
    livekit_api_secret: str = Field(default='', alias='LIVEKIT_API_SECRET')


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    '''Return a cached Settings instance and sync key environment variables.'''
    settings = Settings()

    env_sync_map = {
        'GOOGLE_API_KEY': settings.google_api_key,
        'JINA_API_KEY': settings.jina_api_key,
        'GROQ_API_KEY': settings.groq_api_key,
    }
    for env_key, raw_val in env_sync_map.items():
        cleaned = (raw_val or '').strip()
        if cleaned and not (os.getenv(env_key) or '').strip():
            os.environ[env_key] = cleaned

    return settings


if __name__ == '__main__':
    cfg = get_settings()
    print('Service:', cfg.service_name)
    print('Gemini chat model:', cfg.gemini_chat_model)
    print('Jina embedding model:', cfg.jina_embedding_model)
    print('Retrieval method:', cfg.retrieval_method)
    print('Jina API key loaded:', bool(cfg.jina_api_key.strip()))
    print('Groq API key loaded:', bool(cfg.groq_api_key.strip()))