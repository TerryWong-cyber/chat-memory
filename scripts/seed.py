"""Seed a few sample memories for local development / smoke testing.

Run on the SERVER (requires a reachable Postgres+pgvector and the embedding server)::

    python -m scripts.seed
    # or: python scripts/seed.py

── EXTERNAL INTEGRATION: depends on DATABASE_URL + EMBEDDING_* being wired up in .env ──
"""

from __future__ import annotations

import asyncio
import uuid

from chat_memory.llm.embedder import get_embedder
from chat_memory.schema.memory import (
    Memory,
    MemorySource,
    MemoryStatus,
    MemoryType,
    SensitivityLevel,
)
from chat_memory.storage.db import AsyncSessionLocal
from chat_memory.storage.memory_store import SqlAlchemyMemoryStore

USER_ID = "demo"

SAMPLES = [
    dict(
        type=MemoryType.USER_PROFILE,
        content="The user is a senior backend engineer who works mostly in Python.",
        keywords=["backend", "engineer", "python", "senior"],
        structured_data={"role": "senior backend engineer", "primary_language": "Python"},
        importance=0.9,
    ),
    dict(
        type=MemoryType.PREFERENCE,
        content="The user prefers terse answers without markdown tables in chat.",
        keywords=["terse", "answers", "no tables"],
        structured_data={"preference_key": "style", "preference_value": "terse", "scope": "global"},
        importance=0.8,
    ),
    dict(
        type=MemoryType.PROJECT,
        content="The user is building a memory agent for LLM chat using LangGraph and pgvector.",
        keywords=["memory agent", "langgraph", "pgvector", "llm"],
        structured_data={
            "project_name": "chat-memory",
            "goal": "persistent multi-type memory for LLM chat",
            "stack": ["langgraph", "langchain", "pgvector", "python"],
            "status": "active",
        },
        importance=0.85,
    ),
    dict(
        type=MemoryType.WORKFLOW,
        content="The user writes tests before refactoring and uses conventional commit messages.",
        keywords=["tests", "refactoring", "conventional commits"],
        structured_data={
            "workflow_name": "development style",
            "conventions": ["test-first refactoring", "conventional-commits"],
        },
        importance=0.7,
    ),
]


async def main() -> None:
    embedder = get_embedder()
    async with AsyncSessionLocal() as db:
        store = SqlAlchemyMemoryStore(db)
        for s in SAMPLES:
            memory = Memory(
                id=str(uuid.uuid4()),
                user_id=USER_ID,
                type=s["type"],
                content=s["content"],
                keywords=s["keywords"],
                structured_data=s["structured_data"],
                source=MemorySource.USER_EXPLICIT,
                importance=s["importance"],
                sensitivity=SensitivityLevel.NON_SENSITIVE,
                status=MemoryStatus.ACTIVE,
                version=1,
            )
            vec = await embedder.embed(memory.content)
            saved = await store.upsert(memory, vec)
            print(f"seeded {saved.type.value:12} {saved.id}")
        await db.commit()
    print(f"Done: seeded {len(SAMPLES)} memories for user '{USER_ID}'.")


if __name__ == "__main__":
    asyncio.run(main())
