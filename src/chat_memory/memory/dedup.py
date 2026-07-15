"""Dedup / supersede logic for newly extracted memories.

When a candidate is (near-)identical to an existing active memory (cosine similarity >=
``dedup_threshold``), we SUPERSEDE it: mark the old one ``superseded`` and insert a new version
linked via ``supersedes``. This keeps the latest wording while preserving history.

(Refinement candidate: distinguish "update" from "redundant restatement" and, in the redundant
case, just bump the old memory's importance/access instead of creating a new version. See
CLAUDE.md §16 open questions.)
"""

from __future__ import annotations

from ..llm.interfaces import Embedder
from ..schema.memory import Memory
from ..storage.interfaces import MemoryStore


async def persist_with_dedup(
    memory: Memory,
    store: MemoryStore,
    embedder: Embedder,
    dedup_threshold: float,
) -> Memory:
    """Embed ``memory.content``, check for a near-duplicate, then supersede or insert."""
    vec = await embedder.embed(memory.content)

    duplicate = await store.find_near_duplicate(
        user_id=memory.user_id,
        type=memory.type.value,
        vec=vec,
        threshold=dedup_threshold,
    )
    if duplicate:
        memory.version = (duplicate.version or 1) + 1
        return await store.supersede(duplicate.id, memory, vec)

    return await store.upsert(memory, vec)
