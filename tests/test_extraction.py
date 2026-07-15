"""Tests for memory extraction: worth-saving gate, parsing, and persistence."""

from __future__ import annotations

import pytest

from chat_memory.config import Settings
from chat_memory.memory.extraction import (
    ExtractionService,
    parse_candidates,
    should_save,
)
from chat_memory.schema.memory import MemoryCandidate, MemorySource, SensitivityLevel
from chat_memory.schema.session import ChatMessage

CAND_USER_EXPLICIT = """[
  {"should_save": true, "type": "preference", "category": "style",
   "content": "User prefers terse answers", "keywords": ["terse", "answers"],
   "source": "user_explicit", "sensitivity": "non_sensitive",
   "importance": 0.8, "confidence": 0.9, "stability": 0.9, "reuse_value": 0.9,
   "specificity": 0.8, "factuality": 0.9,
   "structured_data": {"preference_key": "style", "preference_value": "terse", "scope": "global"}}
]"""

CAND_SENSITIVE = """[
  {"should_save": true, "type": "user_profile", "content": "User password is hunter2",
   "source": "auto_extracted", "sensitivity": "restricted",
   "importance": 0.9, "confidence": 0.9, "stability": 0.9, "reuse_value": 0.9,
   "specificity": 0.9, "factuality": 1.0}
]"""

CAND_LOW_SCORE = """[
  {"should_save": true, "type": "workflow", "content": "User sighed loudly",
   "source": "auto_extracted", "sensitivity": "non_sensitive",
   "importance": 0.1, "confidence": 0.2, "stability": 0.1, "reuse_value": 0.1,
   "specificity": 0.2, "factuality": 0.3}
]"""


async def _extract(default_complete: str, fake_embedder, fake_memory_store):
    from fakes import FakeLLM

    llm = FakeLLM(default_complete=default_complete)
    svc = ExtractionService(llm, fake_embedder, fake_memory_store)
    return await svc.extract(
        "u1", "s1", [ChatMessage(role="user", content="some message")]
    )


async def test_user_explicit_is_always_saved(fake_embedder, fake_memory_store):
    saved = await _extract(CAND_USER_EXPLICIT, fake_embedder, fake_memory_store)
    assert len(saved) == 1
    assert saved[0].source == MemorySource.USER_EXPLICIT
    assert saved[0].sensitivity == SensitivityLevel.NON_SENSITIVE
    assert saved[0].id in fake_memory_store.memories


async def test_sensitive_is_never_saved(fake_embedder, fake_memory_store):
    saved = await _extract(CAND_SENSITIVE, fake_embedder, fake_memory_store)
    assert saved == []
    assert fake_memory_store.memories == {}


async def test_low_score_auto_extracted_is_dropped(fake_embedder, fake_memory_store):
    # score = 0.30*0.1 + 0.25*0.1 + 0.20*0.1 + 0.15*0.2 + 0.10*0.3 = 0.135 < 0.55
    saved = await _extract(CAND_LOW_SCORE, fake_embedder, fake_memory_store)
    assert saved == []


def test_should_save_gate_rules():
    s = Settings()

    explicit = MemoryCandidate(
        should_save=True, type="preference", content="x", source=MemorySource.USER_EXPLICIT
    )
    assert should_save(explicit, s) is True

    sensitive = MemoryCandidate(
        should_save=True,
        type="user_profile",
        content="x",
        sensitivity=SensitivityLevel.RESTRICTED,
        source=MemorySource.USER_EXPLICIT,
    )
    assert should_save(sensitive, s) is False  # sensitivity wins over explicit

    high = MemoryCandidate(
        should_save=True, type="project", content="x", importance=1.0,
        reuse_value=1.0, stability=1.0, specificity=1.0, factuality=1.0,
    )
    assert should_save(high, s) is True

    low = MemoryCandidate(
        should_save=True, type="workflow", content="x", importance=0.1,
        reuse_value=0.1, stability=0.1, specificity=0.1, factuality=0.1,
    )
    assert should_save(low, s) is False


def test_parse_candidates_handles_fences_and_prose():
    raw = "Here you go:\n```json\n[{\"should_save\": true, \"type\": \"preference\", \"content\": \"x\"}]\n```"
    cands = parse_candidates(raw)
    assert len(cands) == 1
    assert cands[0].content == "x"

    assert parse_candidates("not json at all") == []
    assert parse_candidates("[]") == []
