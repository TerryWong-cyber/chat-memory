"""Canonical memory schema.

This is the contract shared by the DB layer, extraction output, recall, injection, and the API.
Kept free of heavy third-party deps (pydantic only) so core logic and tests stay importable
without sqlalchemy / pgvector installed.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class MemoryType(str, Enum):
    USER_PROFILE = "user_profile"
    PREFERENCE = "preference"
    PROJECT = "project"
    WORKFLOW = "workflow"


class MemorySource(str, Enum):
    AUTO_EXTRACTED = "auto_extracted"  # inferred by the agent from the conversation
    USER_EXPLICIT = "user_explicit"  # user said "remember that..."
    SYSTEM_INFERRED = "system_inferred"  # derived from behavior across sessions


class SensitivityLevel(str, Enum):
    NON_SENSITIVE = "non_sensitive"
    PERSONAL = "personal"  # personal but allowed; gated before reuse
    SENSITIVE = "sensitive"  # never persisted unless explicitly authorized
    RESTRICTED = "restricted"  # never persisted (PII / secrets / credentials)


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"  # replaced by a newer version
    ARCHIVED = "archived"


class MemoryTier(str, Enum):
    LONG_TERM = "long_term"  # durable, time-independent fact (supersede on change)
    EPISODIC = "episodic"  # time-bound event / temporary state (decays, has expires_at)


class Memory(BaseModel):
    """A single long-term memory object."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    session_id: Optional[str] = None  # origin session

    # classification
    type: MemoryType
    tier: MemoryTier = MemoryTier.LONG_TERM
    category: Optional[str] = None
    content: str  # canonical, self-contained statement, e.g. "User prefers Python 3.12"
    structured_data: dict[str, Any] = Field(default_factory=dict)  # per-type fields (see below)

    # retrieval aids
    keywords: list[str] = Field(default_factory=list)

    # provenance
    source: MemorySource = MemorySource.AUTO_EXTRACTED

    # extraction quality dimensions (each 0.0–1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    reuse_value: float = Field(default=0.5, ge=0.0, le=1.0)
    sensitivity: SensitivityLevel = SensitivityLevel.NON_SENSITIVE

    # lifecycle / linking
    status: MemoryStatus = MemoryStatus.ACTIVE
    version: int = 1
    supersedes: Optional[str] = None  # id of the memory this one replaces

    # access stats (feed recency/frequency scoring)
    access_count: int = 0
    last_accessed_at: Optional[datetime] = None

    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    event_time: Optional[datetime] = None  # when an episodic event happened (recall recency anchor)
    expires_at: Optional[datetime] = None  # optional TTL; episodic memories decay

    # NOTE: content_vector is DB-only and never materialized on this model.


# ── structured_data sub-schemas (documented canonical shapes) ───────────────
#
# user_profile:  {name?, role?, domain_expertise:[str], primary_language?,
#                 timezone?, languages:[str], seniority?}
# preference:    {preference_key:str, preference_value:str, scope:"global"|"project"|"session"}
# project:       {project_name:str, goal:str, stack:[str], repo?, constraints:[str],
#                 status:"planning"|"active"|"paused"|"done", deadline?}
# workflow:      {workflow_name:str, trigger?, steps:[str], tools:[str], conventions:[str]}


class MemoryCandidate(BaseModel):
    """Raw extraction output from the LLM, before the worth-saving gate and dedup.

    This matches the JSON the extraction prompt asks the model to return (see
    ``memory/prompts/extraction.py``).
    """

    should_save: bool
    type: MemoryType
    tier: MemoryTier = MemoryTier.LONG_TERM
    category: Optional[str] = None
    content: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    keywords: list[str] = Field(default_factory=list)
    source: MemorySource = MemorySource.AUTO_EXTRACTED
    sensitivity: SensitivityLevel = SensitivityLevel.NON_SENSITIVE
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    reuse_value: float = Field(default=0.5, ge=0.0, le=1.0)
    # Extraction-time-only judgments (not persisted as columns; feed the worth-saving gate).
    specificity: float = Field(default=0.5, ge=0.0, le=1.0)  # concrete vs vague
    factuality: float = Field(default=0.5, ge=0.0, le=1.0)  # stated fact vs speculation
    event_time: Optional[datetime] = None  # ISO timestamp for episodic facts (else null)
