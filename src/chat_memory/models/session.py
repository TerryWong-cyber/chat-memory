"""SQLAlchemy ORM model for the ``sessions`` table (short-term memory)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import DateTime, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from ..schema.session import ChatMessage, SessionState
from .base import Base


class SessionModel(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, index=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    def to_schema(self) -> SessionState:
        return SessionState(
            id=self.id,
            user_id=self.user_id,
            summary=self.summary,
            messages=[ChatMessage(**m) for m in (self.messages or [])],
            token_count=self.token_count,
            message_count=self.message_count,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )
