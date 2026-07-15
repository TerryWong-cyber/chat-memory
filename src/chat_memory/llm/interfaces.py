"""Protocol interfaces for the LLM, embedder, and reranker.

These are intentionally dependency-free (only typing) so that the core logic in
``chat_memory.memory`` and the test suite can depend on Protocols and inject fakes,
without importing langchain / langchain_openai / sentence-transformers.

Concrete implementations live in ``llm_client.py``, ``embedder.py``, ``reranker.py``.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLM(Protocol):
    """Minimal chat-LLM interface used by extraction, compression, and generation."""

    async def complete(self, system: str | None, user: str) -> str:
        """Return the assistant's text for an optional system prompt + a single user turn."""
        ...

    async def chat(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant's text for an OpenAI-style messages list.

        Each item: ``{"role": "user"|"assistant"|"system", "content": str}``.
        """
        ...


@runtime_checkable
class Embedder(Protocol):
    """Embedding interface. ``dim`` MUST match the DB vector column (settings.embedding_dim)."""

    dim: int

    async def embed(self, text: str) -> list[float]: ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class Reranker(Protocol):
    """Cross-encoder reranker interface (e.g. bge-reranker)."""

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        """Re-score ``(query, documents[i])`` pairs and return sorted results.

        Returns a list of ``(original_index, relevance_score)`` sorted by score descending.
        ``top_n`` optionally truncates the returned list.
        """
        ...


# A lightweight structured-output marker; concrete LLM impls may also offer JSON-mode.
LLMMessage = dict[str, Any]
