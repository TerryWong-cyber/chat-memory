"""Short-term memory: the conversation window + rolling summary for a session."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """A single message in the short-term window."""

    model_config = ConfigDict(from_attributes=True)

    role: str  # "user" | "assistant" | "system"
    content: str
    tokens: int = 0
    created_at: Optional[datetime] = None


class SessionState(BaseModel):
    """The persisted short-term state of one session.

    - ``messages`` holds the recent raw window (kept verbatim).
    - ``summary`` is the rolling LLM summary of everything older than the window.
    Compression (see ``memory/compression.py``) folds old messages into ``summary``.
    """

    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    summary: Optional[str] = None
    messages: list[ChatMessage] = Field(default_factory=list)
    token_count: int = 0
    message_count: int = 0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
