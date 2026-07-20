"""``MemoryAgent`` ── the library entrypoint.

Wires the external clients once (LLM / embedder / reranker) and, per call, opens a fresh DB
session and builds the per-call services + LangGraph. Exposes both the full ``chat`` turn and
direct memory CRUD for callers that want fine-grained control.
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from pydantic import BaseModel

from .graph.builder import build_graph
from .graph.nodes import GraphDeps
from .llm.embedder import get_embedder
from .llm.interfaces import Embedder, LLM, Reranker
from .llm.llm_client import get_llm
from .llm.reranker import get_reranker
from .memory.compression import CompressionService
from .memory.extraction import ExtractionService
from .memory.recall import RecallService
from .observability.langfuse import get_langfuse_handler
from .schema.memory import Memory
from .storage.db import AsyncSessionLocal
from .storage.memory_store import SqlAlchemyMemoryStore
from .storage.session_store import SqlAlchemySessionStore

logger = logging.getLogger(__name__)


class ChatResult(BaseModel):
    reply: str
    session_id: str
    recalled_memory_ids: list[str] = []
    new_memory_ids: list[str] = []


class MemoryAgent:
    """The memory agent. Construct once, call ``chat`` per turn."""

    def __init__(
        self,
        llm: Optional[LLM] = None,
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.llm: LLM = llm or get_llm()
        self.embedder: Embedder = embedder or get_embedder()
        # reranker may be None when RERANK_ENABLED=false.
        self.reranker: Optional[Reranker] = reranker if reranker is not None else get_reranker()

    async def chat(
        self,
        user_id: str,
        user_message: str,
        session_id: Optional[str] = None,
    ) -> ChatResult:
        """Run one full chat turn: recall → generate → extract → update short-term (→ compress)."""
        session_id = session_id or uuid.uuid4().hex
        handler = get_langfuse_handler(user_id=user_id, session_id=session_id)

        async with AsyncSessionLocal() as db:
            store = SqlAlchemyMemoryStore(db)
            session_store = SqlAlchemySessionStore(db)

            recall = RecallService(self.embedder, store, self.llm, self.reranker)
            extraction = ExtractionService(self.llm, self.embedder, store)
            compression = CompressionService(self.llm)
            deps = GraphDeps(
                recall=recall,
                extraction=extraction,
                compression=compression,
                llm=self.llm,
                session_store=session_store,
                memory_store=store,
            )
            graph = build_graph(deps)

            session = await session_store.get(session_id)
            if session is None:
                session = await session_store.create(session_id, user_id)

            initial_state = {
                "user_id": user_id,
                "session_id": session_id,
                "user_message": user_message,
                "session": session,
                "recalled_memories": [],
                "recalled_memory_ids": [],
                "new_memory_ids": [],
                "needs_compression": False,
                "meta": {},
            }
            try:
                final_state = await graph.ainvoke(
                    initial_state,
                    config={"callbacks": [handler] if handler else []},
                )
                await db.commit()
            except Exception:
                await db.rollback()
                logger.exception("chat turn failed for session=%s", session_id)
                raise

        return ChatResult(
            reply=final_state.get("reply") or "",
            session_id=session_id,
            recalled_memory_ids=final_state.get("recalled_memory_ids", []),
            new_memory_ids=final_state.get("new_memory_ids", []),
        )

    async def recall(
        self,
        query: str,
        user_id: str,
        types: Optional[list[str]] = None,
        weight_profile: str = "default",
    ) -> list[Memory]:
        """Standalone recall (no generation). Useful for debugging / external callers."""
        async with AsyncSessionLocal() as db:
            store = SqlAlchemyMemoryStore(db)
            service = RecallService(self.embedder, store, self.llm, self.reranker)
            return await service.recall(query, user_id, types, weight_profile)

    async def add_memory(self, memory: Memory) -> Memory:
        """Persist an explicit memory (e.g. via the API). Embeds and stores it."""
        async with AsyncSessionLocal() as db:
            store = SqlAlchemyMemoryStore(db)
            vec = await self.embedder.embed(memory.content)
            saved = await store.upsert(memory, vec)
            await db.commit()
            return saved

    async def list_memories(
        self, user_id: str, type: Optional[str] = None, limit: int = 100
    ) -> list[Memory]:
        async with AsyncSessionLocal() as db:
            store = SqlAlchemyMemoryStore(db)
            return await store.list_memories(user_id, type, limit)

    async def forget(self, memory_id: str) -> bool:
        """Soft-delete (archive) a memory by id."""
        async with AsyncSessionLocal() as db:
            store = SqlAlchemyMemoryStore(db)
            ok = await store.archive(memory_id)
            await db.commit()
            return ok

    async def expire_due(self) -> int:
        """Archive active memories whose ``expires_at`` has passed (mainly episodic TTL).

        Run periodically via ``scripts/expire.py`` (cron / systemd timer).
        """
        async with AsyncSessionLocal() as db:
            store = SqlAlchemyMemoryStore(db)
            n = await store.expire_due()
            await db.commit()
            return n
