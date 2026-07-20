"""Memory extraction: worth-saving judgment + structured extraction + dedup persist.

Pipeline: LLM extraction prompt -> parse JSON -> per-candidate worth-saving gate ->
persist_with_dedup. Pure logic, depends only on the ``LLM`` / ``Embedder`` / ``MemoryStore``
protocols (inject fakes in tests).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from ..config import Settings, settings as default_settings
from ..llm.interfaces import Embedder, LLM
from ..schema.memory import (
    Memory,
    MemoryCandidate,
    MemorySource,
    MemoryStatus,
    MemoryTier,
    SensitivityLevel,
)
from ..schema.session import ChatMessage
from ..storage.interfaces import MemoryStore
from .dedup import persist_with_dedup
from .prompts.extraction import EXTRACTION_SYSTEM, format_exchange

logger = logging.getLogger(__name__)

# Worth-saving gate weights (see CLAUDE.md §5.2). Long-term rewards stability + cross-session reuse.
_GATE_WEIGHTS = {
    "importance": 0.30,
    "reuse_value": 0.25,
    "stability": 0.20,
    "specificity": 0.15,
    "factuality": 0.10,
}

# Episodic gate: stability is deliberately omitted (episodic facts are transient by design); the
# bar is lower because episodic memories auto-expire (see EPISODIC_DEFAULT_TTL_DAYS).
_EPISODIC_GATE_WEIGHTS = {
    "importance": 0.40,
    "reuse_value": 0.30,  # near-term utility
    "specificity": 0.20,
    "factuality": 0.10,
}


def should_save(candidate: MemoryCandidate, settings: Settings) -> bool:
    """Multi-dimensional worth-saving decision, branched by tier.

    Hard rules:
      - SENSITIVE / RESTRICTED content is NEVER saved.
      - USER_EXPLICIT (user asked to remember) is ALWAYS saved (when not sensitive).
    Otherwise a tier-specific weighted score must reach its threshold:
      - long_term  -> stability-weighted, threshold = save_threshold
      - episodic   -> stability-agnostic, threshold = episodic_save_threshold (lower)
    """
    if candidate.sensitivity in (SensitivityLevel.SENSITIVE, SensitivityLevel.RESTRICTED):
        return False
    if candidate.source == MemorySource.USER_EXPLICIT:
        return True
    if candidate.tier == MemoryTier.EPISODIC:
        weights, threshold = _EPISODIC_GATE_WEIGHTS, settings.episodic_save_threshold
    else:
        weights, threshold = _GATE_WEIGHTS, settings.save_threshold
    score = sum(getattr(candidate, dim) * weight for dim, weight in weights.items())
    return score >= threshold


def candidate_to_memory(
    candidate: MemoryCandidate, user_id: str, session_id: Optional[str], settings: Settings
) -> Memory:
    """Build a Memory from a passing candidate. Episodic memories get event_time + expires_at."""
    event_time = candidate.event_time if candidate.tier == MemoryTier.EPISODIC else None
    expires_at: Optional[datetime] = None
    if candidate.tier == MemoryTier.EPISODIC:
        base = candidate.event_time or datetime.now(timezone.utc)
        if base.tzinfo is None:
            base = base.replace(tzinfo=timezone.utc)
        expires_at = base + timedelta(days=settings.episodic_default_ttl_days)

    return Memory(
        id=str(uuid.uuid4()),
        user_id=user_id,
        session_id=session_id,
        type=candidate.type,
        tier=candidate.tier,
        category=candidate.category,
        content=candidate.content,
        structured_data=candidate.structured_data,
        keywords=candidate.keywords,
        source=candidate.source,
        importance=candidate.importance,
        confidence=candidate.confidence,
        stability=candidate.stability,
        reuse_value=candidate.reuse_value,
        sensitivity=candidate.sensitivity,
        status=MemoryStatus.ACTIVE,
        version=1,
        event_time=event_time,
        expires_at=expires_at,
    )


def parse_candidates(raw: str) -> list[MemoryCandidate]:
    """Robustly parse an LLM JSON array (tolerates fences / surrounding prose)."""
    text = raw.strip()
    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # Fall back to slicing from the first '[' to the matching last ']'.
    if not text.startswith("["):
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Extraction output was not valid JSON: %.200s", text)
        return []
    if not isinstance(data, list):
        return []
    candidates: list[MemoryCandidate] = []
    for item in data:
        try:
            candidates.append(MemoryCandidate.model_validate(item))
        except Exception as exc:  # skip malformed entries, keep the rest
            logger.warning("Skipping malformed candidate: %s", exc)
    return candidates


class ExtractionService:
    """Orchestrates extraction for one exchange."""

    def __init__(
        self,
        llm: LLM,
        embedder: Embedder,
        store: MemoryStore,
        settings: Settings = default_settings,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.settings = settings

    async def extract(
        self,
        user_id: str,
        session_id: Optional[str],
        exchange: list[ChatMessage],
    ) -> list[Memory]:
        """Extract memories worth saving from ``exchange`` and persist them. Returns saved ones."""
        if not self.settings.extraction_enabled or not exchange:
            return []

        # Inject the current date so the model can resolve relative time ("today", "this week").
        today = datetime.now(timezone.utc).date().isoformat()
        user_prompt = f"Today is {today} (UTC).\n\nExchange:\n{format_exchange(exchange)}"
        raw = await self.llm.complete(EXTRACTION_SYSTEM, user_prompt)
        saved: list[Memory] = []
        for candidate in parse_candidates(raw):
            if not candidate.should_save:
                continue
            if not should_save(candidate, self.settings):
                continue
            memory = candidate_to_memory(candidate, user_id, session_id, self.settings)
            try:
                persisted = await persist_with_dedup(
                    memory, self.store, self.embedder, self.settings.dedup_threshold
                )
                saved.append(persisted)
            except Exception as exc:  # one bad memory must not abort the whole turn
                logger.exception("Failed to persist extracted memory: %s", exc)
        return saved
