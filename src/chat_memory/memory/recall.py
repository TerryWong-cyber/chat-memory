"""Memory recall: hybrid retrieval -> weighted Final Score -> threshold filter
-> cross-encoder rerank -> adaptive re-retrieval.

Depends only on protocol clients (``Embedder`` / ``MemoryStore`` / ``Reranker`` / ``LLM``), so
the whole pipeline is unit-testable with fakes.
"""

from __future__ import annotations

import logging
import math
from collections import namedtuple
from datetime import datetime, timezone
from typing import Optional

from ..config import Settings, settings as default_settings
from ..llm.interfaces import Embedder, LLM, Reranker
from ..schema.memory import Memory, MemoryTier
from ..storage.interfaces import MemoryStore
from .prompts.extraction import REFORMULATION_SYSTEM

logger = logging.getLogger(__name__)

Weights = namedtuple("Weights", ["semantic", "keyword", "recency", "importance"])


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def recency_score(memory: Memory, now: datetime, half_life_days: int) -> float:
    """Exponential time decay in [0, 1]: ``exp(-age_days / half_life)``."""
    ref = memory.event_time or memory.updated_at or memory.created_at
    if ref is None:
        return 0.0
    if ref.tzinfo is None:  # treat naive timestamps as UTC
        ref = ref.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - ref).total_seconds() / 86400.0)
    return math.exp(-age_days / max(1, half_life_days))


class RecallService:
    """The recall pipeline. Stateless w.r.t. the DB beyond the injected store."""

    def __init__(
        self,
        embedder: Embedder,
        store: MemoryStore,
        llm: LLM,
        reranker: Optional[Reranker] = None,
        settings: Settings = default_settings,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.reranker = reranker
        self.settings = settings

    def _weights(self, profile: str) -> Weights:
        s = self.settings
        if profile == "keyword_led":
            # Strong keyword weight for exact names / identifiers / code / dates.
            return Weights(semantic=0.35, keyword=0.45, recency=0.10, importance=0.10)
        if profile == "semantic_only":
            return Weights(semantic=1.0, keyword=0.0, recency=0.0, importance=0.0)
        # default: from config
        return Weights(
            semantic=s.score_weight_semantic,
            keyword=s.score_weight_keyword,
            recency=s.score_weight_recency,
            importance=s.score_weight_importance,
        )

    def _weights_and_halflife(self, memory: Memory, profile_weights: Weights) -> tuple[Weights, int]:
        """Per-memory weights + recency half-life, by tier.

        Episodic memories weight recency heavily (0.30) and decay on a short half-life
        (episodic_recency_half_life_days). Long-term memories use the profile weights and the
        long half-life.
        """
        if memory.tier == MemoryTier.EPISODIC:
            return (
                Weights(semantic=0.45, keyword=0.15, recency=0.30, importance=0.10),
                self.settings.episodic_recency_half_life_days,
            )
        return profile_weights, self.settings.recency_half_life_days

    async def recall(
        self,
        query: str,
        user_id: str,
        types: Optional[list[str]] = None,
        weight_profile: str = "default",
    ) -> list[Memory]:
        """Run the full recall pipeline and return the final ranked memories."""
        s = self.settings
        w = self._weights(weight_profile)
        now = datetime.now(timezone.utc)

        vec = await self.embedder.embed(query)
        scored = await self._retrieve_and_score(query, vec, user_id, types, w, now)

        # Adaptive re-retrieval: if too few survive the threshold, reformulate and merge.
        attempts = 0
        while True:
            filtered = [(m, score) for m, score in scored if score >= s.score_threshold]
            enough = len(filtered) >= s.re_retrieve_min_results
            can_retry = (
                s.re_retrieve_enabled and attempts < s.re_retrieve_max_attempts
            )
            if enough or not can_retry:
                break
            attempts += 1
            try:
                alt_query = (await self.llm.complete(REFORMULATION_SYSTEM, query)).strip()
                if alt_query:
                    alt_vec = await self.embedder.embed(alt_query)
                    alt_scored = await self._retrieve_and_score(
                        alt_query, alt_vec, user_id, types, w, now
                    )
                    scored = self._merge_scored(scored, alt_scored)
            except Exception as exc:  # retrieval reformulation is best-effort
                logger.warning("Re-retrieval reformulation failed: %s", exc)
                break

        memories = [m for m, _ in filtered]

        # Cross-encoder rerank (optional): final relevance ordering.
        if self.reranker and memories:
            memories = await self._rerank(query, memories)

        final = memories[: s.recall_final_k]
        # Update access stats for everything we actually use.
        for m in final:
            try:
                await self.store.touch(m.id)
            except Exception as exc:  # never let a stat bump break the reply
                logger.warning("store.touch failed for %s: %s", m.id, exc)
        return final

    async def _retrieve_and_score(
        self,
        query: str,
        vec: list[float],
        user_id: str,
        types: Optional[list[str]],
        w: Weights,
        now: datetime,
    ) -> list[tuple[Memory, float]]:
        """Hybrid retrieval + Final Score. Returns ``(memory, score)`` sorted desc."""
        s = self.settings
        sem_rows = await self.store.search_semantic(user_id, vec, s.recall_top_k, types)
        # For semantic_only we can skip keyword entirely.
        kw_rows = (
            await self.store.search_keyword(user_id, query, s.recall_top_k, types)
            if w.keyword > 0
            else []
        )

        # cosine_distance (pgvector) = 1 - cosine_similarity  -> similarity = 1 - distance.
        sem_by_id: dict[str, tuple[Memory, float]] = {
            m.id: (m, clamp(1.0 - dist)) for m, dist in sem_rows
        }

        # Keyword scores are not normalized across the set; max-normalize to [0, 1].
        kw_max = max((score for _, score in kw_rows), default=0.0)
        kw_norm = kw_max if kw_max > 0 else 1.0
        kw_by_id: dict[str, tuple[Memory, float]] = {
            m.id: (m, score / kw_norm) for m, score in kw_rows
        }

        all_ids = set(sem_by_id) | set(kw_by_id)
        scored: list[tuple[Memory, float]] = []
        for mid in all_ids:
            entry = sem_by_id.get(mid) or kw_by_id.get(mid)
            if entry is None:
                continue
            memory = entry[0]
            sem_sim = sem_by_id[mid][1] if mid in sem_by_id else 0.0
            kw_match = kw_by_id[mid][1] if mid in kw_by_id else 0.0
            mw, half_life = self._weights_and_halflife(memory, w)
            rec = recency_score(memory, now, half_life)
            imp = clamp(memory.importance)
            score = (
                mw.semantic * sem_sim
                + mw.keyword * kw_match
                + mw.recency * rec
                + mw.importance * imp
            )
            scored.append((memory, score))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored

    @staticmethod
    def _merge_scored(
        a: list[tuple[Memory, float]], b: list[tuple[Memory, float]]
    ) -> list[tuple[Memory, float]]:
        """Union two scored lists by memory id, keeping the higher score. Sorted desc."""
        merged: dict[str, tuple[Memory, float]] = {}
        for memory, score in (*a, *b):
            existing = merged.get(memory.id)
            if existing is None or score > existing[1]:
                merged[memory.id] = (memory, score)
        out = list(merged.values())
        out.sort(key=lambda t: t[1], reverse=True)
        return out

    async def _rerank(self, query: str, memories: list[Memory]) -> list[Memory]:
        """Cross-encoder rerank by ``(query, content)`` relevance."""
        assert self.reranker is not None
        documents = [m.content for m in memories]
        order = await self.reranker.rerank(query, documents, top_n=self.settings.rerank_top_n)
        return [memories[idx] for idx, _ in order]
