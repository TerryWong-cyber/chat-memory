"""FastAPI HTTP wrapper around ``MemoryAgent``.

Run on the server::

    uvicorn chat_memory.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..agent import ChatResult, MemoryAgent
from ..schema.memory import Memory, MemorySource, MemoryStatus, MemoryType, SensitivityLevel

app = FastAPI(title="chat-memory", version="0.1.0")

# Singleton agent ── external clients are constructed once (see CLAUDE.md §11).
agent = MemoryAgent()


# ── request / response models ───────────────────────────────────────────────


class ChatRequest(BaseModel):
    user_id: str
    message: str
    session_id: Optional[str] = None  # omit to start a new session


class MemoryCreate(BaseModel):
    user_id: str
    type: MemoryType
    content: str
    category: Optional[str] = None
    structured_data: dict = Field(default_factory=dict)
    keywords: list[str] = Field(default_factory=list)
    source: MemorySource = MemorySource.USER_EXPLICIT
    importance: float = 0.7
    sensitivity: SensitivityLevel = SensitivityLevel.NON_SENSITIVE


class RecallRequest(BaseModel):
    user_id: str
    query: str
    types: Optional[list[str]] = None
    weight_profile: str = "default"


# ── routes ──────────────────────────────────────────────────────────────────


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResult)
async def chat(req: ChatRequest) -> ChatResult:
    """Run one chat turn with memory recall + extraction."""
    return await agent.chat(
        user_id=req.user_id, user_message=req.message, session_id=req.session_id
    )


@app.post("/memories", response_model=Memory)
async def create_memory(req: MemoryCreate) -> Memory:
    """Persist an explicit memory."""
    memory = Memory(
        id=str(uuid.uuid4()),
        user_id=req.user_id,
        type=req.type,
        category=req.category,
        content=req.content,
        structured_data=req.structured_data,
        keywords=req.keywords,
        source=req.source,
        importance=req.importance,
        sensitivity=req.sensitivity,
        status=MemoryStatus.ACTIVE,
        version=1,
    )
    return await agent.add_memory(memory)


@app.get("/memories", response_model=list[Memory])
async def list_memories(user_id: str, type: Optional[str] = None, limit: int = 100) -> list[Memory]:
    return await agent.list_memories(user_id, type=type, limit=limit)


@app.delete("/memories/{memory_id}")
async def delete_memory(memory_id: str) -> dict[str, bool]:
    ok = await agent.forget(memory_id)
    if not ok:
        raise HTTPException(status_code=404, detail="memory not found or already archived")
    return {"ok": True}


@app.post("/memories/recall", response_model=list[Memory])
async def recall_memories(req: RecallRequest) -> list[Memory]:
    """Standalone recall for debugging / external pipelines."""
    return await agent.recall(req.query, req.user_id, types=req.types, weight_profile=req.weight_profile)
