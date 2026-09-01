"""Dedup / supersede with an LLM judge (retrieval + decide).

Two stages:
  1. RETRIEVE — embed the new memory and pull similar existing memories with cosine >=
     ``dedup_candidate_threshold`` (a wide net; this is what vector search is good at).
  2. DECIDE — for each candidate, an LLM classifies the relationship as:
       - ``update``   : same attribute, new value → SUPERSEDE the old with the new.
       - ``redundant``: same information restated  → DROP the new (bump the old as reconfirmation).
       - ``distinct`` : different fact            → KEEP BOTH (store the new).
     The first candidate that yields update/redundant wins (highest-similarity first); if all are
     distinct, the new memory is stored normally.

Vector similarity alone can't separate "same fact, new value" from "related but different", so the
LLM decides. When ``DEDUP_LLM_ENABLED=false`` it falls back to cosine-only supersede at
``dedup_threshold``.
"""

from __future__ import annotations

import logging

from ..config import Settings
from ..llm.interfaces import Embedder, LLM
from ..schema.memory import Memory
from ..storage.interfaces import MemoryStore
from .prompts.dedup import build_judge_prompt

logger = logging.getLogger(__name__)

UPDATE = "update"
REDUNDANT = "redundant"
DISTINCT = "distinct"


async def persist_with_dedup(
    memory: Memory,
    store: MemoryStore,
    embedder: Embedder,
    llm: LLM,
    settings: Settings,
) -> Memory:
    """Embed ``memory``, retrieve similar candidates, let the LLM decide, then act."""
    if not settings.dedup_enabled:
        vec = await embedder.embed(memory.content)
        return await store.upsert(memory, vec)

    vec = await embedder.embed(memory.content)

    # 1. Retrieve candidate existing memories (wide net, same user + type).
    rows = await store.search_semantic(
        memory.user_id, vec, settings.dedup_candidate_topk, [memory.type.value]
    )
    candidates = [
        (m, _clamp(1.0 - dist))
        for m, dist in rows
        if (1.0 - dist) >= settings.dedup_candidate_threshold
    ]
    candidates.sort(key=lambda t: t[1], reverse=True)

    if not candidates:
        return await store.upsert(memory, vec)

    # 2. Decide.
    if settings.dedup_llm_enabled:
        decision, target = await _llm_decide(llm, memory, candidates)
    else:
        top_mem, top_sim = candidates[0]
        decision, target = (UPDATE, top_mem) if top_sim >= settings.dedup_threshold else (DISTINCT, None)

    # 3. Act.
    if decision == UPDATE and target is not None:
        memory.version = (target.version or 1) + 1
        logger.info("dedup: UPDATE -> new supersedes %s", target.id)
        return await store.supersede(target.id, memory, vec)

    if decision == REDUNDANT and target is not None:
        logger.info("dedup: REDUNDANT -> drop new, keep %s", target.id)
        try:
            await store.touch(target.id)  # reconfirmation bump
        except Exception:
            logger.debug("dedup: touch failed for %s", target.id)
        return target

    logger.info("dedup: DISTINCT -> store new memory")
    return await store.upsert(memory, vec)


async def _llm_decide(llm: LLM, memory: Memory, candidates: list[tuple[Memory, float]]):
    """Judge candidates most-similar-first; return (decision, target) on the first update/redundant."""
    for cand, _sim in candidates:
        verdict = await _judge(llm, memory, cand)
        if verdict in (UPDATE, REDUNDANT):
            return verdict, cand
    return DISTINCT, None


async def _judge(llm: LLM, new_mem: Memory, old_mem: Memory) -> str:
    prompt = build_judge_prompt(old_mem, new_mem)
    try:
        out = await llm.complete(None, prompt)
    except Exception:
        logger.exception("dedup judge LLM call failed; defaulting to distinct")
        return DISTINCT
    token = (out.strip().lower().split() or [""])[0]
    if token.startswith(("update", "replace", "change", "supersede")):
        return UPDATE
    if token.startswith(("redundant", "same", "duplicate", "restat")):
        return REDUNDANT
    return DISTINCT


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))
