"""Short-term memory compression + token counting.

When a session exceeds ``SHORT_TERM_MAX_TOKENS`` or ``SHORT_TERM_MAX_MESSAGES``, the oldest
messages (beyond the kept-recent window) are folded into a rolling LLM ``summary``. The summary
is also a good source for long-term extraction (cheap place to catch durable facts).
"""

from __future__ import annotations

import logging

from ..config import Settings, settings as default_settings
from ..llm.interfaces import LLM
from ..schema.session import SessionState
from .prompts.extraction import SUMMARY_SYSTEM

logger = logging.getLogger(__name__)

# Cache the tiktoken encoder; vLLM models are unknown to tiktoken, so default to cl100k_base.
_ENCODER = None


def count_tokens(text: str) -> int:
    """Best-effort token count. Uses tiktoken when available, else a length heuristic."""
    global _ENCODER
    if not text:
        return 0
    if _ENCODER is None:
        try:
            import tiktoken

            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER = False  # mark unavailable
    if _ENCODER:
        return len(_ENCODER.encode(text))
    return max(0, len(text) // 4)


def message_tokens(content: str, declared: int) -> int:
    """Prefer a declared token count, else estimate."""
    return declared if declared > 0 else count_tokens(content)


class CompressionService:
    def __init__(self, llm: LLM, settings: Settings = default_settings) -> None:
        self.llm = llm
        self.settings = settings

    def needs_compression(self, session: SessionState) -> bool:
        # Use the actual window length (robust to sessions whose cached counters aren't synced,
        # e.g. freshly constructed/loaded). Fall back to recomputing tokens when token_count is 0.
        n_messages = len(session.messages)
        token_count = session.token_count or sum(
            message_tokens(m.content, m.tokens) for m in session.messages
        )
        return (
            token_count > self.settings.short_term_max_tokens
            or n_messages > self.settings.short_term_max_messages
        )

    async def compress(self, session: SessionState) -> SessionState:
        """Fold older messages into the rolling summary; keep the recent window verbatim."""
        keep = self.settings.compression_keep_recent
        if len(session.messages) <= keep:
            return session  # nothing to compress yet

        older = session.messages[:-keep]
        recent = session.messages[-keep:]

        prior = f"Prior summary:\n{session.summary}\n\n" if session.summary else ""
        transcript = "\n".join(f"{m.role}: {m.content}" for m in older)
        new_summary = await self.llm.complete(
            SUMMARY_SYSTEM, f"{prior}Conversation to compress:\n{transcript}"
        )
        new_summary = new_summary.strip() or session.summary

        session.summary = new_summary
        session.messages = recent
        session.message_count = len(recent)
        session.token_count = count_tokens(new_summary or "") + sum(
            message_tokens(m.content, m.tokens) for m in recent
        )
        return session
