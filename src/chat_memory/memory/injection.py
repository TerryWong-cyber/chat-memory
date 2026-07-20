"""Prompt composition: inject recalled long-term memory + short-term context into the prompt.

Output is an OpenAI-style ``messages`` list ready for the LLM. Memories are grouped by type
under a ``<memory>`` block, the rolling summary (if any) goes in ``<conversation_summary>``,
and the short-term window is appended verbatim. A token budget bounds the memory block.
"""

from __future__ import annotations

from typing import Optional

from ..schema.memory import Memory, MemoryTier, MemoryType
from ..schema.session import ChatMessage
from .compression import count_tokens

DEFAULT_SYSTEM = (
    "You are a helpful assistant with persistent memory. Use the provided memory only when "
    "relevant to the user's current message; do not over-rely on it or mention that you have it."
)

# Display order + labels for the grouped memory block.
_TYPE_LABELS = {
    MemoryType.USER_PROFILE: ("User Profile", "## User Profile"),
    MemoryType.PREFERENCE: ("Preferences", "## Preferences"),
    MemoryType.PROJECT: ("Active Projects", "## Active Projects"),
    MemoryType.WORKFLOW: ("Working Style", "## Working Style"),
}

DEFAULT_INJECTION_MAX_TOKENS = 1500


def _memory_one_liner(memory: Memory) -> str:
    """A compact, self-contained line per memory. ``content`` is already canonical."""
    sd = memory.structured_data or {}
    extras = [f"{k}: {v}" for k, v in sd.items() if v not in (None, "", [])]
    return f"{memory.content}" + (f"  ({'; '.join(extras)})" if extras else "")


def _episodic_line(memory: Memory) -> str:
    """An episodic memory rendered WITH its date, so the LLM treats it as time-bound, not current."""
    when = memory.event_time or memory.created_at
    date_str = when.date().isoformat() if when else "undated"
    return f"({date_str}) {_memory_one_liner(memory)}"


def format_memory_block(
    recalled: list[Memory], max_tokens: int = DEFAULT_INJECTION_MAX_TOKENS
) -> str:
    """Render recalled memories into a bounded ``<memory>`` block.

    Long-term memories are grouped by type. Episodic memories go under a separate
    ``## Recent Context`` section, each prefixed with its date so the model sees WHEN they
    happened (and won't treat stale events as current).
    """
    if not recalled:
        return ""

    long_term_by_type: dict[MemoryType, list[Memory]] = {}
    episodic: list[Memory] = []
    for m in recalled:
        # Skip restricted memories defensively (they should never have been recalled).
        if m.sensitivity.value == "restricted":
            continue
        if m.tier == MemoryTier.EPISODIC:
            episodic.append(m)
        else:
            long_term_by_type.setdefault(m.type, []).append(m)

    lines: list[str] = ["<memory>"]

    def _push(line: str) -> bool:
        """Append a line unless it would exceed the token budget. Returns False when truncated."""
        if count_tokens("\n".join(lines + [line])) > max_tokens:
            lines.append("- …(more memories omitted)")
            return False
        lines.append(line)
        return True

    for mtype in (MemoryType.USER_PROFILE, MemoryType.PREFERENCE, MemoryType.PROJECT, MemoryType.WORKFLOW):
        items = long_term_by_type.get(mtype)
        if not items:
            continue
        if not _push(_TYPE_LABELS[mtype][1]):
            return "\n".join(lines)
        for m in items:
            if not _push(f"- {_memory_one_liner(m)}"):
                return "\n".join(lines)

    if episodic:
        if not _push("## Recent Context (time-bound; check the date — may be stale)"):
            return "\n".join(lines)
        for m in episodic:
            if not _push(f"- {_episodic_line(m)}"):
                return "\n".join(lines)

    lines.append("</memory>")
    return "\n".join(lines)


def build_messages(
    recalled: list[Memory],
    summary: Optional[str],
    window: list[ChatMessage],
    system: Optional[str] = None,
    injection_max_tokens: int = DEFAULT_INJECTION_MAX_TOKENS,
) -> list[dict[str, str]]:
    """Compose the final messages list for the generation LLM call."""
    system_blocks: list[str] = []
    base = system or DEFAULT_SYSTEM

    memory_block = format_memory_block(recalled, injection_max_tokens)
    if memory_block:
        system_blocks.append(f"{base}\n\n{memory_block}")
    else:
        system_blocks.append(base)

    if summary:
        system_blocks.append(f"<conversation_summary>\n{summary}\n</conversation_summary>")

    messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_blocks)}]
    for m in window:
        messages.append({"role": m.role, "content": m.content})
    return messages
