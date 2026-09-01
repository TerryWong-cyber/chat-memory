"""Prompt for the dedup LLM judge.

Vector search only RETRIEVES similar existing memories; it can't tell whether a new fact
*updates* an old one (same attribute, new value), is a *redundant* restatement, or is a
*distinct* fact that merely looks similar. The LLM makes that call.
"""

from __future__ import annotations

from ...schema.memory import Memory


def build_judge_prompt(old: Memory, new: Memory) -> str:
    return (
        "You are a memory deduplication judge. Decide the relationship between an EXISTING fact "
        "and a NEW fact about the same user.\n"
        "- update: the NEW fact CHANGES or REPLACES the EXISTING one — same attribute, new value. "
        "Example: EXISTING 'prefers dark theme', NEW 'prefers light theme'.\n"
        "- redundant: the NEW fact is the SAME information, just restated. "
        "Example: EXISTING 'is a Python developer', NEW 'primary language is Python'.\n"
        "- distinct: DIFFERENT facts, even if topically related. "
        "Example: EXISTING 'prefers Python', NEW 'prefers terse answers'.\n\n"
        f"EXISTING (type={old.type.value}): {old.content}\n"
        f"NEW (type={new.type.value}): {new.content}\n\n"
        "Reply with ONE word on the first line — update, redundant, or distinct — then a short reason."
    )
