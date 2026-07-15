"""Protocol interfaces for the persistence layer.

Dependency-free Protocols so core logic and tests inject fakes without importing
sqlalchemy / pgvector. The concrete SQLAlchemy implementation is in ``storage/``.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from ..schema.memory import Memory
from ..schema.session import SessionState


@runtime_checkable
class MemoryStore(Protocol):
    """Long-term memory persistence + retrieval. All access is scoped by ``user_id``."""

    async def upsert(self, memory: Memory, content_vector: list[float] | None = None) -> Memory:
        """Insert a new memory (id is generated client-side). ``content_vector`` is the embedding
        of ``memory.content``; optional because some callers (tests) omit it. Returns the stored memory."""
        ...

    async def supersede(
        self, old_id: str, new: Memory, content_vector: list[float] | None = None
    ) -> Memory:
        """Mark ``old_id`` as ``superseded`` and insert ``new`` (with ``new.supersedes=old_id``)."""
        ...

    async def search_semantic(
        self,
        user_id: str,
        query_vec: list[float],
        top_k: int,
        types: Optional[list[str]] = None,
    ) -> list[tuple[Memory, float]]:
        """HNSW cosine search. Returns ``(memory, cosine_distance)`` pairs, ascending distance.

        ``cosine_distance`` is pgvector's (1 - cosine_similarity), in [0, 2].
        """
        ...

    async def search_keyword(
        self,
        user_id: str,
        query: str,
        top_k: int,
        types: Optional[list[str]] = None,
    ) -> list[tuple[Memory, float]]:
        """Keyword search (ts_rank FTS + trigram fallback). Returns ``(memory, raw_score)``,
        descending score. Scores are NOT normalized; the caller normalizes against the set."""
        ...

    async def find_near_duplicate(
        self,
        user_id: str,
        type: str,
        vec: list[float],
        threshold: float,
    ) -> Optional[Memory]:
        """Return the nearest active memory with cosine_similarity >= ``threshold``,
        or None. ``threshold`` is a similarity (0–1), not a distance."""
        ...

    async def touch(self, memory_id: str) -> None:
        """Bump ``access_count`` and ``last_accessed_at`` (called after a memory is recalled)."""
        ...

    async def expire_due(self) -> int:
        """Archive active memories whose ``expires_at`` has passed. Returns the count archived."""
        ...

    async def list_memories(
        self, user_id: str, type: Optional[str] = None, limit: int = 100
    ) -> list[Memory]:
        """List active memories for a user, optionally filtered by type."""
        ...

    async def get(self, memory_id: str) -> Optional[Memory]:
        """Fetch one memory by id."""
        ...

    async def archive(self, memory_id: str) -> bool:
        """Mark a memory ``archived`` (soft delete). Returns whether a row was affected."""
        ...


@runtime_checkable
class SessionStore(Protocol):
    """Short-term memory persistence (conversation window + summary)."""

    async def get(self, session_id: str) -> Optional[SessionState]: ...

    async def save(self, session: SessionState) -> SessionState:
        """Upsert a session's full state."""
        ...

    async def create(self, session_id: str, user_id: str) -> SessionState:
        """Create an empty session if it does not exist; return it."""
        ...
