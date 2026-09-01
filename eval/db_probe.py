"""Direct Postgres probes for the eval framework.

These bypass the ORM so we can inspect rows the public store hides (superseded memories, raw
status/tier/event_time/expires_at) and mutate state for the expiry sub-test. All writes are
scoped to the ``eval_`` user prefix so real user data is never touched.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from chat_memory.storage.db import AsyncSessionLocal

# Everything the eval creates lives under user_ids starting with this prefix.
EVAL_USER_PREFIX = "eval_"

# Columns inspected by the evaluators.
_MEM_COLS = (
    "id, type, tier, category, status, version, content, supersedes, source, sensitivity, "
    "importance, event_time, expires_at, keywords"
)


async def cleanup_eval_data() -> int:
    """Delete all eval-owned memories + sessions (scoped to ``eval_%``). Returns rows deleted.

    Safe to run any time: it only ever touches user_ids starting with ``eval_``.
    """
    async with AsyncSessionLocal() as db:
        m = (
            await db.execute(text("DELETE FROM memories WHERE user_id LIKE :p"), {"p": f"{EVAL_USER_PREFIX}%"})
        ).rowcount or 0
        s = (
            await db.execute(text("DELETE FROM sessions WHERE user_id LIKE :p"), {"p": f"{EVAL_USER_PREFIX}%"})
        ).rowcount or 0
        await db.commit()
        return int(m) + int(s)


async def fetch_user_memories(user_id: str) -> list[dict[str, Any]]:
    """Return ALL memories for a user (every status), as plain dicts."""
    async with AsyncSessionLocal() as db:
        rows = (
            await db.execute(text(f"SELECT {_MEM_COLS} FROM memories WHERE user_id = :u"), {"u": user_id})
        ).mappings().all()
    return [dict(r) for r in rows]


async def set_expires_past_for(user_id: str, content_contains: str) -> int:
    """Force expires_at of matching memories to 1 hour ago (for the episodic-expiry sub-test)."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text(
                "UPDATE memories SET expires_at = NOW() - INTERVAL '1 hour' "
                "WHERE user_id = :u AND content ILIKE :c"
            ),
            {"u": user_id, "c": f"%{content_contains}%"},
        )
        await db.commit()
        return int(result.rowcount or 0)
