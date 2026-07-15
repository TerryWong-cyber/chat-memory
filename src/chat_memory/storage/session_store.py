"""PostgreSQL implementation of ``SessionStore`` (short-term memory persistence)."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..models.session import SessionModel
from ..schema.session import SessionState


class SqlAlchemySessionStore:
    """Concrete ``SessionStore``."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, session_id: str) -> Optional[SessionState]:
        model = await self.session.get(SessionModel, session_id)
        return model.to_schema() if model else None

    async def save(self, state: SessionState) -> SessionState:
        """Upsert the full session state."""
        stmt = pg_insert(SessionModel).values(
            id=state.id,
            user_id=state.user_id,
            summary=state.summary,
            messages=[m.model_dump(mode="json") for m in state.messages],
            token_count=state.token_count,
            message_count=state.message_count,
        )
        # On conflict, update every mutable field.
        stmt = stmt.on_conflict_do_update(
            index_elements=[SessionModel.id],
            set_={
                "summary": stmt.excluded.summary,
                "messages": stmt.excluded.messages,
                "token_count": stmt.excluded.token_count,
                "message_count": stmt.excluded.message_count,
            },
        )
        await self.session.execute(stmt)
        await self.session.flush()
        return (await self.get(state.id)) or state

    async def create(self, session_id: str, user_id: str) -> SessionState:
        """Create an empty session if it does not exist; return it."""
        existing = await self.get(session_id)
        if existing:
            return existing
        stmt = pg_insert(SessionModel).values(id=session_id, user_id=user_id).on_conflict_do_nothing()
        await self.session.execute(stmt)
        await self.session.flush()
        return (await self.get(session_id)) or SessionState(id=session_id, user_id=user_id)
