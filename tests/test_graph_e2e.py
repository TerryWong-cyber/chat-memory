"""End-to-end test of the LangGraph chat turn (with fakes)."""

from __future__ import annotations

from chat_memory.config import Settings
from chat_memory.graph import GraphDeps, build_graph
from chat_memory.memory.compression import CompressionService
from chat_memory.memory.extraction import ExtractionService
from chat_memory.memory.recall import RecallService
from chat_memory.schema.session import ChatMessage, SessionState
from fakes import (
    FakeEmbedder,
    FakeLLM,
    FakeMemoryStore,
    FakeReranker,
    FakeSessionStore,
)


async def test_chat_turn_runs_full_pipeline_and_compresses():
    llm = FakeLLM(
        default_chat="the answer",
        responses={"Conversation to compress": "FINAL SUMMARY"},
        default_complete="[]",  # extraction yields nothing
    )
    embedder = FakeEmbedder()
    store = FakeMemoryStore()
    session_store = FakeSessionStore()

    # Force compression on by setting a tiny message cap; pre-seed the window.
    compression = CompressionService(
        llm, settings=Settings(short_term_max_messages=0, compression_keep_recent=2)
    )
    deps = GraphDeps(
        recall=RecallService(embedder, store, llm, FakeReranker()),
        extraction=ExtractionService(llm, embedder, store),
        compression=compression,
        llm=llm,
        session_store=session_store,
        memory_store=store,
    )

    session = SessionState(
        id="s1",
        user_id="u1",
        messages=[ChatMessage(role="user", content=f"history {i}") for i in range(4)],
    )
    await session_store.save(session)

    graph = build_graph(deps)
    initial_state = {
        "user_id": "u1",
        "session_id": "s1",
        "user_message": "what is the answer?",
        "session": session,
        "recalled_memories": [],
        "recalled_memory_ids": [],
        "new_memory_ids": [],
        "needs_compression": False,
        "meta": {},
    }
    final = await graph.ainvoke(initial_state)

    assert final["reply"] == "the answer"
    assert final["new_memory_ids"] == []
    # update_stm added 2 messages (4 -> 6), then compress kept the recent 2.
    final_session: SessionState = final["session"]
    assert len(final_session.messages) == 2
    assert final_session.summary == "FINAL SUMMARY"
