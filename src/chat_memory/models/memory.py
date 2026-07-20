"""SQLAlchemy ORM model for the ``memories`` table (mirrors ``sql/schema.sql``).

NOTE: ``content_vector`` uses ``Vector(settings.embedding_dim)`` — the dimension MUST equal
``EMBEDDING_DIM`` (.env) and the actual embedding model. Change them together.
The generated ``tsv`` column is intentionally NOT mapped (it is ``GENERATED ALWAYS``);
keyword search references it via a SQL literal column.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from pgvector.sqlalchemy import Vector

from ..config import settings
from ..schema.memory import (
    Memory,
    MemorySource,
    MemoryStatus,
    MemoryTier,
    MemoryType,
    SensitivityLevel,
)
from .base import Base


class MemoryModel(Base):
    __tablename__ = "memories"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[str] = mapped_column(Text, index=True)
    session_id: Mapped[Optional[str]] = mapped_column(Text)

    type: Mapped[str] = mapped_column(Text)
    tier: Mapped[str] = mapped_column(Text, default=MemoryTier.LONG_TERM.value, index=True)
    category: Mapped[Optional[str]] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    # ── EXTERNAL INTEGRATION: dim must match the embedding model + sql/schema.sql ──
    content_vector: Mapped[Optional[list[float]]] = mapped_column(
        Vector(settings.embedding_dim), nullable=True
    )
    structured_data: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    keywords: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)

    source: Mapped[str] = mapped_column(Text, default=MemorySource.AUTO_EXTRACTED.value)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    stability: Mapped[float] = mapped_column(Float, default=0.5)
    reuse_value: Mapped[float] = mapped_column(Float, default=0.5)
    sensitivity: Mapped[str] = mapped_column(Text, default=SensitivityLevel.NON_SENSITIVE.value)

    status: Mapped[str] = mapped_column(Text, default=MemoryStatus.ACTIVE.value, index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    supersedes: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id")
    )

    access_count: Mapped[int] = mapped_column(Integer, default=0)
    last_accessed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    event_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_schema(self) -> Memory:
        """Convert the ORM row to the canonical Pydantic ``Memory``."""
        return Memory(
            id=str(self.id),
            user_id=self.user_id,
            session_id=self.session_id,
            type=MemoryType(self.type),
            tier=MemoryTier(self.tier),
            category=self.category,
            content=self.content,
            structured_data=self.structured_data or {},
            keywords=list(self.keywords or []),
            source=MemorySource(self.source),
            importance=self.importance,
            confidence=self.confidence,
            stability=self.stability,
            reuse_value=self.reuse_value,
            sensitivity=SensitivityLevel(self.sensitivity),
            status=MemoryStatus(self.status),
            version=self.version,
            supersedes=str(self.supersedes) if self.supersedes else None,
            access_count=self.access_count,
            last_accessed_at=self.last_accessed_at,
            created_at=self.created_at,
            updated_at=self.updated_at,
            event_time=self.event_time,
            expires_at=self.expires_at,
        )
