"""Embedding client ── two backends behind the ``Embedder`` protocol.

── EXTERNAL INTEGRATION (TODO: wire up) ──
- ``OpenAICompatibleEmbedder``: any OpenAI-compatible embedding HTTP server (Infinity / TEI / vLLM)
  configured via ``EMBEDDING_BASE_URL`` + ``EMBEDDING_MODEL``.
- ``HuggingFaceEmbedder``: in-process ``sentence-transformers`` (requires the ``[local]`` extra).

Pick via ``EMBEDDING_BACKEND``. ``dim`` MUST equal ``EMBEDDING_DIM`` and the DB vector column.
"""

from __future__ import annotations

import asyncio

from ..config import settings
from .interfaces import Embedder


class OpenAICompatibleEmbedder:
    """Embeddings from an OpenAI-compatible HTTP server (Infinity / TEI / vLLM)."""

    def __init__(self) -> None:
        # Imported lazily so the module is importable without langchain_openai installed.
        from langchain_openai import OpenAIEmbeddings

        self._embedder = OpenAIEmbeddings(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            check_embedding_ctx_length=False
        )
        self.dim = settings.embedding_dim

    async def embed(self, text: str) -> list[float]:
        return await self._embedder.aembed_query(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await self._embedder.aembed_documents(texts)


class HuggingFaceEmbedder:
    """In-process embeddings via ``sentence-transformers`` (requires ``[local]`` extra).

    The underlying model is synchronous, so calls are offloaded to a thread.
    """

    def __init__(self) -> None:
        from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore[import-not-found]

        self._embedder = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        # Infer dim from a probe embedding (keeps it in sync with the model automatically).
        self.dim = len(self._embedder.embed_query("dimension probe"))

    async def embed(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embedder.embed_query, text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embedder.embed_documents, texts)


def get_embedder() -> Embedder:
    """Factory selecting the backend from ``EMBEDDING_BACKEND``."""
    backend = settings.embedding_backend.lower()
    if backend == "huggingface":
        return HuggingFaceEmbedder()
    if backend == "openai_compatible":
        return OpenAICompatibleEmbedder()
    raise ValueError(
        f"Unknown EMBEDDING_BACKEND={backend!r}; expected 'openai_compatible' or 'huggingface'."
    )
