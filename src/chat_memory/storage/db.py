"""Async database engine + session factory.

── EXTERNAL INTEGRATION (TODO: wire up) ──
The ``DATABASE_URL`` comes from ``.env`` and must point at a PostgreSQL instance with the
``vector`` and ``pg_trgm`` extensions. Create the schema with ``sql/schema.sql`` or Alembic.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ..config import settings

# pool_pre_ping avoids "stale connection" errors across long idle periods.
engine = create_async_engine(settings.database_url, pool_pre_ping=True, future=True)

AsyncSessionLocal = async_sessionmaker(
    engine, expire_on_commit=False, class_=AsyncSession
)


async def get_session() -> AsyncSession:
    """FastAPI dependency yielding an ``AsyncSession``."""
    async with AsyncSessionLocal() as session:
        yield session
