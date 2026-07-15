"""LangGraph nodes. Each takes ``(state, deps)`` and returns a partial-state update dict.

``deps`` (a ``GraphDeps``) is bound via ``functools.partial`` in ``builder.py``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ..llm.interfaces import LLM
from ..memory.compression import CompressionService, count_tokens, message_tokens
from ..memory.extraction import ExtractionService
from ..memory.injection import build_messages
from ..memory.recall import RecallService
from ..schema.session import ChatMessage, SessionState
from ..storage.interfaces import MemoryStore, SessionStore
from .state import ChatState

logger = logging.getLogger(__name__)


@dataclass
class GraphDeps:
    """Services injected into every node."""

    recall: RecallService
    extraction: ExtractionService
    compression: CompressionService
    llm: LLM
    session_store: SessionStore
    memory_store: MemoryStore


async def recall_node(state: ChatState, deps: GraphDeps) -> dict[str, Any]:
    """Retrieve relevant long-term memories for the user's message."""
    memories = await deps.recall.recall(
        query=state["user_message"],
        user_id=state["user_id"],
    )
    return {
        "recalled_memories": memories,
        "recalled_memory_ids": [m.id for m in memories],
    }


def compose_node(state: ChatState) -> dict[str, Any]:
    """Build the OpenAI-style messages list (injected memory + summary + short-term window)."""
    session: SessionState = state["session"]
    messages = build_messages(
        recalled=state.get("recalled_memories", []),
        summary=session.summary,
        window=session.messages,
    )
    # Ensure the current user message is the final turn (it may already be in the window
    # if the caller appended it; otherwise append it).
    if not messages or messages[-1].get("content") != state["user_message"]:
        messages.append({"role": "user", "content": state["user_message"]})
    return {"prompt_messages": messages}


async def generate_node(state: ChatState, deps: GraphDeps) -> dict[str, Any]:
    """Call the LLM to produce the reply."""
    reply = await deps.llm.chat(state["prompt_messages"])
    return {"reply": reply}


async def extract_node(state: ChatState, deps: GraphDeps) -> dict[str, Any]:
    """Extract worth-saving memories from the latest exchange (user msg + reply)."""
    exchange = [
        ChatMessage(role="user", content=state["user_message"]),
        ChatMessage(role="assistant", content=state["reply"] or ""),
    ]
    saved = await deps.extraction.extract(
        user_id=state["user_id"],
        session_id=state["session_id"],
        exchange=exchange,
    )
    return {"new_memory_ids": [m.id for m in saved]}


async def update_stm_node(state: ChatState, deps: GraphDeps) -> dict[str, Any]:
    """Append the new turn to the short-term window, persist, and check compression."""
    session: SessionState = state["session"]
    user_msg = ChatMessage(
        role="user", content=state["user_message"], tokens=count_tokens(state["user_message"])
    )
    asst_msg = ChatMessage(
        role="assistant", content=state["reply"] or "", tokens=count_tokens(state["reply"] or "")
    )
    session.messages.extend([user_msg, asst_msg])
    session.message_count = len(session.messages)
    session.token_count = count_tokens(session.summary or "") + sum(
        message_tokens(m.content, m.tokens) for m in session.messages
    )
    await deps.session_store.save(session)
    needs = deps.compression.needs_compression(session)
    return {"session": session, "needs_compression": needs}


async def compress_node(state: ChatState, deps: GraphDeps) -> dict[str, Any]:
    """Compress the now-overlong short-term window and persist."""
    session: SessionState = state["session"]
    session = await deps.compression.compress(session)
    await deps.session_store.save(session)
    return {"session": session, "needs_compression": False}


def route_after_update(state: ChatState) -> str:
    """Conditional edge: compress if the short-term window exceeded its threshold."""
    return "compress" if state.get("needs_compression") else "end"
