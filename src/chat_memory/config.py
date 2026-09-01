"""Application configuration.

Loads from environment / ``.env`` via pydantic-settings. All external endpoints live here;
the user fills in real values on the server. See ``.env.example``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Always look for .env at the repo root (parents[2] of this file:
# src/chat_memory/config.py -> src/chat_memory -> src -> repo root), so the service finds it
# regardless of the cwd it's launched from. Real OS env vars still override file values.
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Central settings. Field names map to UPPER env vars case-insensitively."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE), env_file_encoding="utf-8", extra="ignore"
    )

    # ── PostgreSQL + pgvector ── EXTERNAL INTEGRATION (TODO: wire up) ──
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "chat_memory"
    postgres_user: str = "chat_memory"
    postgres_password: str = ""
    database_url: str = "postgresql+asyncpg://chat_memory:@localhost:5432/chat_memory"

    # ── LLM (vLLM, OpenAI-compatible) ── EXTERNAL INTEGRATION (TODO: wire up) ──
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "Qwen2.5-7B-Instruct"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 4096  # cap shared by chat + extraction JSON; raise if extraction truncates
    llm_request_timeout: int = 60

    # ── Embeddings ── EXTERNAL INTEGRATION (TODO: wire up) ──
    embedding_backend: str = "openai_compatible"  # "openai_compatible" | "huggingface"
    embedding_base_url: str = "http://localhost:8001/v1"
    embedding_api_key: str = "EMPTY"
    embedding_model: str = "bge-large-en-v1.5"
    embedding_dim: int = 1024

    # ── Reranker ── EXTERNAL INTEGRATION (TODO: wire up) ──
    rerank_enabled: bool = True
    rerank_backend: str = "http"  # "http" (TEI /rerank) | "local" (in-process CrossEncoder)
    rerank_base_url: str = "http://localhost:8002"
    reranker_model: str = "bge-reranker-v2-m3"

    # ── Langfuse ── EXTERNAL INTEGRATION (TODO: wire up) ──
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # ── Recall ──
    recall_top_k: int = 10
    recall_final_k: int = 5
    score_weight_semantic: float = 0.6
    score_weight_keyword: float = 0.2
    score_weight_recency: float = 0.1
    score_weight_importance: float = 0.1
    score_threshold: float = 0.35
    recency_half_life_days: int = 30
    rerank_top_n: int = 5
    re_retrieve_enabled: bool = True
    re_retrieve_min_results: int = 2
    re_retrieve_max_attempts: int = 1

    # ── Short-term / compression ──
    short_term_max_tokens: int = 6000
    short_term_max_messages: int = 20
    compression_keep_recent: int = 6

    # ── Extraction ──
    extraction_enabled: bool = True
    save_threshold: float = 0.55

    # ── Dedup / supersede: vector retrieval + LLM judge ──
    dedup_enabled: bool = True
    dedup_llm_enabled: bool = True  # LLM classifies update/redundant/distinct
    dedup_candidate_threshold: float = 0.60  # cosine to become a judge candidate (wide net)
    dedup_candidate_topk: int = 3  # max candidates judged per new memory
    dedup_threshold: float = 0.90  # cosine-only fallback, used only when DEDUP_LLM_ENABLED=false

    # ── Episodic (medium-term) memory ──
    episodic_save_threshold: float = 0.35  # lower bar; episodic facts auto-expire anyway
    episodic_recency_half_life_days: int = 7  # shorter decay than long-term (recency_half_life_days)
    episodic_default_ttl_days: int = 3  # default expires_at window when event_time has no explicit end

    @field_validator("embedding_dim")
    @classmethod
    def _positive_dim(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("EMBEDDING_DIM must be positive")
        return v

    def assert_consistent(self) -> None:
        """Startup sanity checks. Call once on boot.

        - score weights should sum to ~1.0 (the Final Score formula assumes normalized weights)
        - embedding_dim must be > 0 (also enforced by the validator)
        """
        total = (
            self.score_weight_semantic
            + self.score_weight_keyword
            + self.score_weight_recency
            + self.score_weight_importance
        )
        if not 0.99 <= total <= 1.01:
            # Non-fatal: log a warning rather than crash. Weights are tunable per scene.
            import warnings

            warnings.warn(
                f"Score weights sum to {total:.3f}, expected ~1.0. "
                "Recall scores will not be normalized to [0,1].",
                stacklevel=2,
            )


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.assert_consistent()
    return s


# Module-level singleton imported across the codebase.
settings = get_settings()
