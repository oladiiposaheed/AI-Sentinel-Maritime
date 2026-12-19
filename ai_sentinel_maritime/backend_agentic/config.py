# import os
# from dataclasses import dataclass
# from dotenv import load_dotenv

# # Load local .env once at package boundary without overriding existing env vars
# load_dotenv()


# @dataclass(frozen=True)
# class AgenticConfig:
#     groq_api_key: str
#     chat_models: list[str]
#     compliance_api_url: str
#     request_timeout: float


# def get_agentic_config() -> AgenticConfig:
#     api_key = os.getenv('GROQ_API_KEY', '').strip()
#     if not api_key:
#         raise ValueError('GROQ_API_KEY is not set in environment or .env')

#     raw_models = os.getenv('CHAT_MODELS', 'openai/gpt-oss-120b,openai/gpt-oss-20b')
#     models = [m.strip() for m in raw_models.split(',') if m.strip()]
#     if not models:
#         models = ['openai/gpt-oss-120b']

#     compliance_url = os.getenv(
#         'COMPLIANCE_API_URL',
#         'http://127.0.0.1:8001/api/compliance/query',
#     ).strip()

#     timeout_raw = os.getenv('VOICE_RAG_TIMEOUT_SECONDS', '25').strip()
#     try:
#         timeout_val = max(5.0, float(timeout_raw))
#     except ValueError:
#         timeout_val = 25.0

#     return AgenticConfig(
#         groq_api_key=api_key,
#         chat_models=models,
#         compliance_api_url=compliance_url,
#         request_timeout=timeout_val,
#     )