"""PostgreSQL + pgvector implementation of ``MemoryStore``.

All access is scoped by ``user_id`` and ``status='active'`` (unless archiving/superseding).
Keyword search blends ``ts_rank_cd`` full-text (against the generated ``tsv`` column) with a
``pg_trgm`` similarity fallback when FTS yields nothing.
"""

from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import desc, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import func, literal_column

from ..models.memory import MemoryModel
from ..schema.memory import Memory
from ..text import tokenize

# The generated full-text column is not mapped on the ORM; reference it as a literal.
_TSV = literal_column("tsv")


class SqlAlchemyMemoryStore:
    """Concrete ``MemoryStore`` backed by SQLAlchemy + pgvector."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert(
        self, memory: Memory, content_vector: list[float] | None = None
    ) -> Memory:
        model = _memory_to_model(memory, content_vector)
        self.session.add(model)
        await self.session.flush()
        return model.to_schema()

    async def supersede(
        self, old_id: str, new: Memory, content_vector: list[float] | None = None
    ) -> Memory:
        # Mark the old memory superseded.
        await self.session.execute(
            update(MemoryModel)
            .where(MemoryModel.id == uuid.UUID(old_id))
            .values(status="superseded")
        )
        # Insert the new version, linked to the old one.
        new.version = (new.version or 1)
        new.supersedes = old_id
        model = _memory_to_model(new, content_vector)
        self.session.add(model)
        await self.session.flush()
        return model.to_schema()

    async def search_semantic(
        self,
        user_id: str,
        query_vec: list[float],
        top_k: int,
        types: Optional[list[str]] = None,
    ) -> list[tuple[Memory, float]]:
        dist = MemoryModel.content_vector.cosine_distance(query_vec)
        stmt = (
            select(MemoryModel, dist.label("distance"))
            .where(
                MemoryModel.user_id == user_id,
                MemoryModel.status == "active",
                MemoryModel.content_vector.isnot(None),
            )
            .order_by(dist.asc())
            .limit(top_k)
        )
        if types:
            stmt = stmt.where(MemoryModel.type.in_(types))
        rows = (await self.session.execute(stmt)).all()
        return [(model.to_schema(), float(distance)) for model, distance in rows]

    async def search_keyword(
        self,
        user_id: str,
        query: str,
        top_k: int,
        types: Optional[list[str]] = None,
    ) -> list[tuple[Memory, float]]:
        rows = await self._fts_search(user_id, query, top_k, types)
        if not rows:
            # Fallback: trigram similarity (catches typos / partial matches).
            rows = await self._trigram_search(user_id, query, top_k, types)
        return rows

    async def _fts_search(
        self, user_id: str, query: str, top_k: int, types: Optional[list[str]]
    ) -> list[tuple[Memory, float]]:
        # Segment the query (Chinese has no spaces) so FTS can match per-word.
        seg_query = " ".join(tokenize(query)) or query
        tsq = func.plainto_tsquery("simple", seg_query)
        rank = func.ts_rank_cd(_TSV, tsq).label("rank")
        stmt = (
            select(MemoryModel, rank)
            .where(
                MemoryModel.user_id == user_id,
                MemoryModel.status == "active",
                _TSV.op("@@")(tsq),
            )
            .order_by(desc(rank))
            .limit(top_k)
        )
        if types:
            stmt = stmt.where(MemoryModel.type.in_(types))
        rows = (await self.session.execute(stmt)).all()
        return [(model.to_schema(), float(score)) for model, score in rows]

    async def _trigram_search(
        self, user_id: str, query: str, top_k: int, types: Optional[list[str]]
    ) -> list[tuple[Memory, float]]:
        rank = func.similarity(MemoryModel.content, query).label("rank")
        stmt = (
            select(MemoryModel, rank)
            .where(
                MemoryModel.user_id == user_id,
                MemoryModel.status == "active",
                MemoryModel.content.op("%")(query),  # pg_trgm similarity threshold operator
            )
            .order_by(desc(rank))
            .limit(top_k)
        )
        if types:
            stmt = stmt.where(MemoryModel.type.in_(types))
        rows = (await self.session.execute(stmt)).all()
        return [(model.to_schema(), float(score)) for model, score in rows]

    async def find_near_duplicate(
        self,
        user_id: str,
        type: str,
        vec: list[float],
        threshold: float,
    ) -> Optional[Memory]:
        # cosine_similarity >= threshold  <=>  cosine_distance <= (1 - threshold)
        max_dist = 1.0 - threshold
        dist = MemoryModel.content_vector.cosine_distance(vec)
        stmt = (
            select(MemoryModel)
            .where(
                MemoryModel.user_id == user_id,
                MemoryModel.type == type,
                MemoryModel.status == "active",
                MemoryModel.content_vector.isnot(None),
                dist <= max_dist,
            )
            .order_by(dist.asc())
            .limit(1)
        )
        model = (await self.session.execute(stmt)).scalar_one_or_none()
        return model.to_schema() if model else None

    async def touch(self, memory_id: str) -> None:
        await self.session.execute(
            update(MemoryModel)
            .where(MemoryModel.id == uuid.UUID(memory_id))
            .values(access_count=MemoryModel.access_count + 1, last_accessed_at=func.now())
        )

    async def expire_due(self) -> int:
        result = await self.session.execute(
            update(MemoryModel)
            .where(
                MemoryModel.status == "active",
                MemoryModel.expires_at.isnot(None),
                MemoryModel.expires_at <= func.now(),
            )
            .values(status="archived")
        )
        return result.rowcount or 0

    async def list_memories(
        self, user_id: str, type: Optional[str] = None, limit: int = 100
    ) -> list[Memory]:
        stmt = (
            select(MemoryModel)
            .where(MemoryModel.user_id == user_id, MemoryModel.status == "active")
            .order_by(MemoryModel.updated_at.desc())
            .limit(limit)
        )
        if type:
            stmt = stmt.where(MemoryModel.type == type)
        models = (await self.session.execute(stmt)).scalars().all()
        return [m.to_schema() for m in models]

    async def get(self, memory_id: str) -> Optional[Memory]:
        model = await self.session.get(MemoryModel, uuid.UUID(memory_id))
        return model.to_schema() if model else None

    async def archive(self, memory_id: str) -> bool:
        result = await self.session.execute(
            update(MemoryModel)
            .where(MemoryModel.id == uuid.UUID(memory_id), MemoryModel.status == "active")
            .values(status="archived")
        )
        return bool(result.rowcount)


def _memory_to_model(memory: Memory, content_vector: list[float] | None) -> MemoryModel:
    """Map a Pydantic ``Memory`` to a new ORM row (does not set server-default timestamps)."""
    return MemoryModel(
        id=uuid.UUID(memory.id),
        user_id=memory.user_id,
        session_id=memory.session_id,
        type=memory.type.value,
        tier=memory.tier.value,
        category=memory.category,
        content=memory.content,
        content_vector=content_vector,
        structured_data=memory.structured_data,
        keywords=memory.keywords,
        source=memory.source.value,
        importance=memory.importance,
        confidence=memory.confidence,
        stability=memory.stability,
        reuse_value=memory.reuse_value,
        sensitivity=memory.sensitivity.value,
        status=memory.status.value,
        version=memory.version,
        supersedes=uuid.UUID(memory.supersedes) if memory.supersedes else None,
        access_count=memory.access_count,
        last_accessed_at=memory.last_accessed_at,
        event_time=memory.event_time,
        expires_at=memory.expires_at,
    )
