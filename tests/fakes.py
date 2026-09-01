"""In-memory fakes implementing the LLM / embedder / reranker / store Protocols.

Importable as a sibling module by tests (``from fakes import ...``) under pytest's default
prepend import mode. ``FakeMemoryStore`` is a real in-memory vector store so recall scoring can
be exercised end-to-end without any external service.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Optional

from chat_memory.schema.memory import Memory, MemoryStatus
from chat_memory.schema.session import SessionState
from chat_memory.text import tokenize


class FakeLLM:
    """Scriptable LLM. ``complete`` matches a response by substring; ``chat`` returns a reply."""

    def __init__(
        self,
        responses: Optional[dict[str, str]] = None,
        default_complete: str = "[]",
        default_chat: str = "OK",
    ) -> None:
        self.responses = responses or {}
        self.default_complete = default_complete
        self.default_chat = default_chat
        self.calls: list[tuple] = []

    async def complete(self, system: Optional[str], user: str) -> str:
        self.calls.append(("complete", system, user))
        for key, val in self.responses.items():
            if key in user:
                return val
        return self.default_complete

    async def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(("chat", messages))
        return self.default_chat


class FakeEmbedder:
    """Deterministic bag-of-words embedder. Shared tokens -> high cosine similarity."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[hash(token) % self.dim] += 1.0
        return vec

    async def embed(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class FakeReranker:
    """Identity reranker (preserves order); records calls."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def rerank(
        self, query: str, documents: list[str], top_n: Optional[int] = None
    ) -> list[tuple[int, float]]:
        self.calls.append((query, documents))
        ranked = [(i, 1.0) for i in range(len(documents))]
        return ranked[:top_n] if top_n else ranked


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class FakeMemoryStore:
    """In-memory ``MemoryStore`` with real cosine similarity + simple keyword matching."""

    def __init__(self) -> None:
        self.memories: dict[str, Memory] = {}
        self.vectors: dict[str, list[float]] = {}

    async def upsert(self, memory: Memory, content_vector: Optional[list[float]] = None) -> Memory:
        self.memories[memory.id] = memory
        if content_vector is not None:
            self.vectors[memory.id] = content_vector
        return memory

    async def supersede(
        self, old_id: str, new: Memory, content_vector: Optional[list[float]] = None
    ) -> Memory:
        old = self.memories.get(old_id)
        if old:
            old.status = MemoryStatus.SUPERSEDED
        new.supersedes = old_id
        self.memories[new.id] = new
        if content_vector is not None:
            self.vectors[new.id] = content_vector
        return new

    def _active(self, user_id: str, types: Optional[list[str]] = None):
        for m in self.memories.values():
            if m.user_id != user_id or m.status != MemoryStatus.ACTIVE:
                continue
            if types and m.type.value not in types:
                continue
            yield m

    async def search_semantic(
        self, user_id, query_vec, top_k, types=None
    ) -> list[tuple[Memory, float]]:
        scored = []
        for m in self._active(user_id, types):
            vec = self.vectors.get(m.id)
            if vec is None:
                continue
            scored.append((m, 1.0 - _cosine(query_vec, vec)))  # distance = 1 - similarity
        scored.sort(key=lambda t: t[1])
        return scored[:top_k]

    async def search_keyword(
        self, user_id, query, top_k, types=None
    ) -> list[tuple[Memory, float]]:
        tokens = set(tokenize(query))
        scored = []
        for m in self._active(user_id, types):
            text = (m.content + " " + " ".join(m.keywords)).lower()
            overlap = sum(1 for t in tokens if t in text)
            if overlap > 0:
                scored.append((m, float(overlap)))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    async def find_near_duplicate(
        self, user_id, type, vec, threshold
    ) -> Optional[Memory]:
        best, best_sim = None, threshold
        for m in self._active(user_id, [type]):
            stored = self.vectors.get(m.id)
            if stored is None:
                continue
            sim = _cosine(vec, stored)
            if sim >= best_sim:
                best, best_sim = m, sim
        return best

    async def touch(self, memory_id: str) -> None:
        m = self.memories.get(memory_id)
        if m:
            m.access_count += 1
            m.last_accessed_at = datetime.now(timezone.utc)

    async def expire_due(self) -> int:
        now = datetime.now(timezone.utc)
        n = 0
        for m in self.memories.values():
            if m.status == MemoryStatus.ACTIVE and m.expires_at and m.expires_at <= now:
                m.status = MemoryStatus.ARCHIVED
                n += 1
        return n

    async def list_memories(self, user_id, type=None, limit=100) -> list[Memory]:
        out = [m for m in self._active(user_id, [type] if type else None)]
        return out[:limit]

    async def get(self, memory_id: str) -> Optional[Memory]:
        return self.memories.get(memory_id)

    async def archive(self, memory_id: str) -> bool:
        m = self.memories.get(memory_id)
        if m and m.status == MemoryStatus.ACTIVE:
            m.status = MemoryStatus.ARCHIVED
            return True
        return False


class FakeSessionStore:
    def __init__(self) -> None:
        self.sessions: dict[str, SessionState] = {}

    async def get(self, session_id: str) -> Optional[SessionState]:
        return self.sessions.get(session_id)

    async def save(self, state: SessionState) -> SessionState:
        self.sessions[state.id] = state
        return state

    async def create(self, session_id: str, user_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(id=session_id, user_id=user_id)
        return self.sessions[session_id]
