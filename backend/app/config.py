"""Central configuration. Every value can be overridden with an environment variable (see .env.example)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/support"
    cors_origins: str = "http://localhost:3000"

    # LLM providers (both expose OpenAI-compatible chat completions APIs)
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    groq_stt_model: str = "whisper-large-v3-turbo"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-2.5-flash"

    llm_timeout_s: float = 20.0
    llm_max_retries: int = 2           # retries per provider before failing over
    breaker_threshold: int = 3         # consecutive failures that open a provider's circuit
    breaker_cooldown_s: float = 30.0

    # RAG
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    chunk_strategy: str = "heading"    # "heading" (default) or "fixed" (baseline, for evals)
    chunk_max_tokens: int = 400
    chunk_overlap_tokens: int = 60
    retrieval_k: int = 4
    retrieval_min_similarity: float = 0.62   # tuned with evals/retrieval_eval.py

    # Agent
    max_agent_steps: int = 6
    tool_timeout_s: float = 5.0
    history_messages: int = 16


@lru_cache
def get_settings() -> Settings:
    return Settings()
