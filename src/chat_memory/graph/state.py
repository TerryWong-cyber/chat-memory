"""LangGraph state schema for one chat turn."""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from ..schema.memory import Memory
from ..schema.session import SessionState


class ChatState(TypedDict, total=False):
    """Mutable state threaded through the graph.

    The short-term window + summary live on ``session`` (a ``SessionState``). ``prompt_messages``
    is the OpenAI-style messages list built by ``compose`` and consumed by ``generate``.
    """

    user_id: str
    session_id: str
    user_message: str

    session: SessionState  # short-term memory (window + summary)
    recalled_memories: list[Memory]
    prompt_messages: list[dict[str, str]]

    reply: Optional[str]
    new_memory_ids: list[str]
    recalled_memory_ids: list[str]

    needs_compression: bool
    meta: dict[str, Any]
