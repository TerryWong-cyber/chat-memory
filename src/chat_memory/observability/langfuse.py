"""Langfuse tracing integration.

── EXTERNAL INTEGRATION (TODO: wire up) ──
Configured via ``LANGFUSE_*`` env vars. When ``LANGFUSE_ENABLED=false`` or the keys are empty,
``get_langfuse_handler`` returns ``None`` and the app runs untraced (graceful degradation).

The handler is passed to the LangGraph invocation as ``config={"callbacks": [handler]}`` so every
LLM / embedding / retrieval call inside the graph is traced under one trace, tagged with the
``user_id`` + ``session_id``.
"""

from __future__ import annotations

from typing import Optional

from ..config import settings


def get_langfuse_handler(
    user_id: Optional[str] = None, session_id: Optional[str] = None
) -> Optional[object]:
    """Return a Langfuse LangChain ``CallbackHandler``, or ``None`` if tracing is off."""
    if not settings.langfuse_enabled or not settings.langfuse_public_key:
        return None
    try:
        # langfuse v3 SDK exposes the LangChain integration here.
        from langfuse.langchain import CallbackHandler
    except Exception:  # pragma: no cover - langfuse optional
        return None

    return CallbackHandler(
        user_id=user_id,
        session_id=session_id,
        trace_name="chat-memory",
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
