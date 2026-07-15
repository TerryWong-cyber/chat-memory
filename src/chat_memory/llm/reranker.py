"""Cross-encoder reranker ── two backends behind the ``Reranker`` protocol.

── EXTERNAL INTEGRATION (TODO: wire up) ──
- ``HttpReranker``: a Text Embeddings Inference (TEI) ``/rerank`` endpoint, configured via
  ``RERANK_BASE_URL`` + ``RERANKER_MODEL``.
- ``LocalCrossEncoderReranker``: in-process ``sentence-transformers`` ``CrossEncoder``
  (requires the ``[local]`` extra).

Pick via ``RERANK_BACKEND``. Returns ``None`` from the factory when ``RERANK_ENABLED=false``.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import httpx

from ..config import settings
from .interfaces import Reranker


class HttpReranker:
    """bge-reranker served via a TEI ``/rerank`` endpoint.

    TEI ``POST /rerank`` payload: ``{"query": str, "texts": [str], "top_n": int?}``
    Response: ``[{"index": int, "score": float}, ...]`` sorted by score desc.
    """

    def __init__(self) -> None:
        self._url = settings.rerank_base_url.rstrip("/") + "/rerank"
        self._timeout = settings.llm_request_timeout

    async def rerank(
        self, query: str, documents: list[str], top_n: Optional[int] = None
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                self._url,
                json={"query": query, "texts": documents, **({"top_n": top_n} if top_n else {})},
            )
            resp.raise_for_status()
            data = resp.json()
        # Normalize: tolerate {"results": [...]} wrappers and plain lists.
        results = data.get("results", data) if isinstance(data, dict) else data
        ranked = [(int(item["index"]), float(item["score"])) for item in results]
        ranked.sort(key=lambda t: t[1], reverse=True)
        return ranked[:top_n] if top_n else ranked


class LocalCrossEncoderReranker:
    """In-process reranker via ``sentence-transformers`` ``CrossEncoder`` (requires ``[local]``)."""

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

        self._model = CrossEncoder(settings.reranker_model)

    async def rerank(
        self, query: str, documents: list[str], top_n: Optional[int] = None
    ) -> list[tuple[int, float]]:
        if not documents:
            return []

        def _score() -> list[float]:
            pairs = [(query, d) for d in documents]
            return self._model.predict(pairs).tolist()

        scores = await asyncio.to_thread(_score)
        ranked = sorted(enumerate(scores), key=lambda t: t[1], reverse=True)
        return ranked[:top_n] if top_n else ranked


def get_reranker() -> Optional[Reranker]:
    """Factory; returns ``None`` when reranking is disabled (recall then skips the rerank step)."""
    if not settings.rerank_enabled:
        return None
    backend = settings.rerank_backend.lower()
    if backend == "local":
        return LocalCrossEncoderReranker()
    if backend == "http":
        return HttpReranker()
    raise ValueError(
        f"Unknown RERANK_BACKEND={backend!r}; expected 'http' or 'local'."
    )
