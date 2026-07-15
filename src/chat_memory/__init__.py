"""chat-memory: a memory agent for LLM chat.

Library entrypoint::

    from chat_memory import MemoryAgent
    agent = MemoryAgent()
    result = await agent.chat(user_id="u1", user_message="...", session_id="s1")
"""

from __future__ import annotations

from .agent import ChatResult, MemoryAgent
from .schema.memory import Memory, MemoryType, SensitivityLevel

__all__ = [
    "MemoryAgent",
    "ChatResult",
    "Memory",
    "MemoryType",
    "SensitivityLevel",
]

__version__ = "0.1.0"
