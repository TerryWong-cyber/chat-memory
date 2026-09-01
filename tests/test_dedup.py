"""Tests for the LLM-judged dedup (update / redundant / distinct) + cosine fallback.

Uses the in-memory fakes: FakeMemoryStore has real cosine, FakeLLM returns the verdict.
The candidate threshold is set low so retrieval is permissive — these tests exercise the
LLM DECISION, not the retrieval cutoff.
"""

from __future__ import annotations

import uuid

from chat_memory.config import Settings
from chat_memory.memory.dedup import persist_with_dedup
from chat_memory.schema.memory import Memory, MemorySource, MemoryStatus, MemoryType
from fakes import FakeEmbedder, FakeLLM, FakeMemoryStore

USER = "u1"
# Permissive retrieval so the LLM decision is what's under test.
SETTINGS = Settings(dedup_llm_enabled=True, dedup_candidate_threshold=0.3, dedup_candidate_topk=3)


def _mem(content: str, mtype: MemoryType = MemoryType.PREFERENCE) -> Memory:
    return Memory(
        id=str(uuid.uuid4()),
        user_id=USER,
        type=mtype,
        content=content,
        keywords=content.lower().split(),
        source=MemorySource.AUTO_EXTRACTED,
        status=MemoryStatus.ACTIVE,
        version=1,
    )


async def _seed(store: FakeMemoryStore, embedder: FakeEmbedder, content: str) -> Memory:
    m = _mem(content)
    await store.upsert(m, await embedder.embed(content))
    return m


async def test_update_supersedes_old(fake_embedder):
    store = FakeMemoryStore()
    old = await _seed(store, fake_embedder, "user prefers dark ui theme")
    llm = FakeLLM(default_complete="update - theme changed from dark to light")

    out = await persist_with_dedup(_mem("user prefers light ui theme"), store, fake_embedder, llm, SETTINGS)

    assert store.memories[old.id].status == MemoryStatus.SUPERSEDED
    assert out.supersedes == old.id
    assert out.version == 2


async def test_redundant_drops_new_and_bumps_old(fake_embedder):
    store = FakeMemoryStore()
    old = await _seed(store, fake_embedder, "user prefers dark ui theme")
    llm = FakeLLM(default_complete="redundant - same preference restated")

    out = await persist_with_dedup(_mem("user likes dark mode"), store, fake_embedder, llm, SETTINGS)

    assert out.id == old.id                  # returned the existing memory, not the new one
    assert len(store.memories) == 1          # new memory was NOT stored
    assert store.memories[old.id].access_count == 1  # reconfirmation bump


async def test_distinct_keeps_both(fake_embedder):
    store = FakeMemoryStore()
    old = await _seed(store, fake_embedder, "user prefers dark ui theme")
    llm = FakeLLM(default_complete="distinct - different fact")

    new = _mem("user prefers dark ui theme")  # identical text, but LLM says distinct
    out = await persist_with_dedup(new, store, fake_embedder, llm, SETTINGS)

    assert len(store.memories) == 2
    assert store.memories[old.id].status == MemoryStatus.ACTIVE
    assert out.id == new.id


async def test_cosine_fallback_when_llm_disabled(fake_embedder):
    # LLM disabled -> cosine-only supersede at dedup_threshold; FakeLLM must NOT be consulted.
    s = Settings(dedup_llm_enabled=False, dedup_threshold=0.5, dedup_candidate_threshold=0.3)
    store = FakeMemoryStore()
    old = await _seed(store, fake_embedder, "user prefers dark ui theme")
    llm = FakeLLM(default_complete="distinct")  # would say distinct, but LLM path is off

    await persist_with_dedup(_mem("user prefers light ui theme"), store, fake_embedder, llm, s)

    # cosine(dark, light) ~0.8 with the bag-of-words embedder, >= 0.5 -> supersede
    assert store.memories[old.id].status == MemoryStatus.SUPERSEDED
