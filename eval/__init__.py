"""E2E evaluation framework for chat-memory.

Runs the REAL ``MemoryAgent`` (live vLLM + Postgres/pgvector + embeddings) through scripted
cases and scores them with rule checks + an LLM-as-judge. Deliberately does NOT use
``tests/fakes.py``. Run::

    python -m eval.run_eval

See ``eval/README.md``.
"""
