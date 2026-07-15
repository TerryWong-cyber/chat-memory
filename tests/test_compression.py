"""Tests for short-term context compression."""

from __future__ import annotations

from chat_memory.config import Settings
from chat_memory.memory.compression import CompressionService
from chat_memory.schema.session import ChatMessage, SessionState
from fakes import FakeLLM


async def test_compression_folds_older_messages_into_summary():
    settings = Settings(short_term_max_messages=4, compression_keep_recent=2)
    llm = FakeLLM(responses={"Conversation to compress": "COMPRESSED SUMMARY"})
    svc = CompressionService(llm, settings=settings)

    session = SessionState(
        id="s1",
        user_id="u1",
        summary=None,
        messages=[ChatMessage(role="user", content=f"msg {i}") for i in range(6)],
    )
    assert svc.needs_compression(session) is True

    compressed = await svc.compress(session)

    assert len(compressed.messages) == 2  # keep_recent
    assert compressed.summary == "COMPRESSED SUMMARY"
    assert compressed.message_count == 2
    assert compressed.token_count > 0


async def test_compression_noop_when_window_small():
    settings = Settings(short_term_max_messages=4, compression_keep_recent=6)
    svc = CompressionService(FakeLLM(), settings=settings)

    session = SessionState(
        id="s1", user_id="u1", messages=[ChatMessage(role="user", content="hi")]
    )
    out = await svc.compress(session)
    assert len(out.messages) == 1
    assert out.summary is None
