"""LLM client ── wraps a vLLM server (OpenAI-compatible API) behind the ``LLM`` protocol.

── EXTERNAL INTEGRATION (TODO: wire up) ──
Real endpoint/credentials come from env: ``LLM_BASE_URL``, ``LLM_API_KEY``, ``LLM_MODEL``.
vLLM ignores the API key but ``ChatOpenAI`` requires a non-empty value.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config import settings
from .interfaces import LLM

_ROLE_TO_MSG = {
    "system": SystemMessage,
    "user": HumanMessage,
    "assistant": AIMessage,
}


class LLMService:
    """Concrete ``LLM`` backed by ``langchain_openai.ChatOpenAI`` pointed at vLLM."""

    def __init__(self, llm: Optional[ChatOpenAI] = None) -> None:
        self._llm = llm or ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_request_timeout,
        )

    async def complete(self, system: Optional[str], user: str) -> str:
        messages = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(HumanMessage(content=user))
        resp = await self._llm.ainvoke(messages)
        return _content_to_str(resp.content)

    async def chat(self, messages: list[dict[str, str]]) -> str:
        lc_messages = [_ROLE_TO_MSG[m["role"]](content=m["content"]) for m in messages]
        resp = await self._llm.ainvoke(lc_messages)
        return _content_to_str(resp.content)


def _content_to_str(content: object) -> str:
    """LLM responses are usually ``str``, but some providers return a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Concatenate text blocks (e.g. [{"type": "text", "text": "..."}]).
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def get_llm() -> LLMService:
    """Factory used by the agent."""
    return LLMService()
