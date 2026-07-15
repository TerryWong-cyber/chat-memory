"""pytest fixtures. Fake implementations live in ``tests/fakes.py``."""

from __future__ import annotations

import pytest

from fakes import (
    FakeEmbedder,
    FakeLLM,
    FakeMemoryStore,
    FakeReranker,
    FakeSessionStore,
)


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_reranker():
    return FakeReranker()


@pytest.fixture
def fake_memory_store():
    return FakeMemoryStore()


@pytest.fixture
def fake_session_store():
    return FakeSessionStore()
