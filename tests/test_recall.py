"""Tests for the recall pipeline: scoring, threshold filter, rerank."""

from __future__ import annotations

import uuid

from chat_memory.config import Settings
from chat_memory.memory.recall import RecallService
from chat_memory.schema.memory import Memory, MemoryStatus, MemoryType
from fakes import FakeEmbedder, FakeLLM, FakeMemoryStore, FakeReranker


async def _add(store, embedder, user_id, content, mtype=MemoryType.PROJECT):
    memory = Memory(
        id=str(uuid.uuid4()),
        user_id=user_id,
        type=mtype,
        content=content,
        keywords=content.lower().split(),
        status=MemoryStatus.ACTIVE,
    )
    vec = await embedder.embed(content)
    await store.upsert(memory, vec)
    return memory


async def test_recall_returns_only_relevant_memory(fake_embedder):
    store = FakeMemoryStore()
    m1 = await _add(store, fake_embedder, "u1", "python programming language")
    m2 = await _add(store, fake_embedder, "u1", "javascript framework react")

    settings = Settings(re_retrieve_enabled=False)  # isolate scoring from re-retrieval
    svc = RecallService(
        fake_embedder, store, FakeLLM(), FakeReranker(), settings=settings
    )
    result = await svc.recall("python", "u1")

    ids = [m.id for m in result]
    assert m1.id in ids
    assert m2.id not in ids


async def test_recall_reranker_is_invoked(fake_embedder):
    store = FakeMemoryStore()
    await _add(store, fake_embedder, "u1", "python programming language")
    reranker = FakeReranker()

    settings = Settings(re_retrieve_enabled=False)
    svc = RecallService(fake_embedder, store, FakeLLM(), reranker, settings=settings)
    await svc.recall("python", "u1")

    assert reranker.calls, "reranker should be invoked when there are survivors"


async def test_recall_scoped_by_user(fake_embedder):
    store = FakeMemoryStore()
    m_other = await _add(store, fake_embedder, "u2", "python programming language")

    settings = Settings(re_retrieve_enabled=False)
    svc = RecallService(fake_embedder, store, FakeLLM(), FakeReranker(), settings=settings)
    result = await svc.recall("python", "u1")

    assert m_other.id not in [m.id for m in result]


async def test_recall_touches_returned_memories(fake_embedder):
    store = FakeMemoryStore()
    m1 = await _add(store, fake_embedder, "u1", "python programming language")

    settings = Settings(re_retrieve_enabled=False)
    svc = RecallService(fake_embedder, store, FakeLLM(), FakeReranker(), settings=settings)
    await svc.recall("python", "u1")

    assert store.memories[m1.id].access_count == 1
