"""Central configuration. Every value can be overridden with an environment variable (see .env.example)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/support"
    db_max_idle_s: float = 60.0        # recycle idle connections before Neon/proxies drop them
    cors_origins: str = "http://localhost:3000"

    # LLM providers (both expose OpenAI-compatible chat completions APIs)
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    # Groq retired the Llama 3.x models on 2026-08-16; GPT-OSS is its recommended replacement.
    groq_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: str = "low"     # GPT-OSS is a reasoning model; "low" keeps latency and tokens down
    groq_stt_model: str = "whisper-large-v3-turbo"

    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-3.8-flash"   # 2.5 models were retired on 2026-12-01

    llm_timeout_s: float = 20.0
    llm_max_retries: int = 2           # retries per provider before failing over
    breaker_threshold: int = 3         # consecutive failures that open a provider's circuit
    breaker_cooldown_s: float = 30.0
    llm_max_backoff_s: float = 8.0     # cap for Retry-After / exponential backoff between failover rounds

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
