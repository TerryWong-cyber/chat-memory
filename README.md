# chat-memory

A **memory agent for LLM chat**: middleware that gives any chatbot persistent, structured,
multi-type memory across sessions. On every turn it (1) **recalls** relevant long-term memories,
(2) **injects** them into the prompt, (3) **generates** a reply, and (4) **extracts** new
memories worth keeping from the latest exchange.

See **[`CLAUDE.md`](./CLAUDE.md)** for the full architecture, schema, and design rationale.

## Architecture (one-line)

```
user msg → recall (semantic + keyword → score → filter → rerank → maybe re-retrieve)
        → compose_prompt (inject memory + short-term window) → generate (vLLM)
        → extract (worth-saving gate → dedup/supersede → upsert) → update short-term (compress if over threshold)
```

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph + LangChain |
| LLM | Local open-source (Qwen2.5 / Gemma) via **vLLM** (OpenAI-compatible API) |
| Embeddings | Local **BGE** / Qwen-embedding |
| Reranker | Local **bge-reranker** cross-encoder |
| Storage | **PostgreSQL + pgvector** (vectors + structured fields + keyword FTS) |
| Observability | **Langfuse** |
| Interface | Python library **and** FastAPI HTTP wrapper |

## Development workflow (READ THIS)

> **Edit on macOS; run on the Linux server.** Dependencies are installed and the app/tests are
> executed **only on the server**. Do **not** `pip install` / `pytest` / `uvicorn` / `alembic`
> locally — keep the Mac dependency-free. Validate by reading; run on the server.

### On the server

```bash
# 1. Install
pip install -e ".[dev]"
# (optional, only if using in-process embedding/rerank fallbacks)
pip install -e ".[local]"

# 2. Configure
cp .env.example .env          # fill in endpoints (vLLM, Postgres, embeddings, reranker, Langfuse)

# 3. Database (Postgres + pgvector must be reachable)
psql "$DATABASE_URL" -f sql/schema.sql      # or use Alembic (below)

# 4. Run tests (uses fakes — no live services required)
pytest

# 5. Start the API
uvicorn chat_memory.api.main:app --host 0.0.0.0 --port 8000
```

### Migrations (Alembic)

```bash
alembic upgrade head          # apply
alembic revision --autogenerate -m "describe change"
```

## Usage

### Python library

```python
from chat_memory import MemoryAgent

agent = MemoryAgent()
result = await agent.chat(
    user_id="u1",
    session_id="s1",               # omit to start a new session
    user_message="What did we decide about the auth approach?",
)
print(result.reply)
# result.recalled_memory_ids, result.new_memory_ids
```

### HTTP API

```bash
curl -X POST localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","session_id":"s1","message":"remember I prefer terse answers"}'
```

Endpoints: `POST /chat`, `POST /memories`, `GET /memories`, `DELETE /memories/{id}`,
`POST /memories/recall`, `GET /health`.

## Project layout

See [`CLAUDE.md`](./CLAUDE.md) §13 for the full tree. Highlights:

```
src/chat_memory/
  schema/      # Pydantic Memory model + enums (the canonical contract)
  models/      # SQLAlchemy ORM (mirror of sql/schema.sql)
  storage/     # DB access layer (interfaces + impl)  ── EXTERNAL: Postgres ──
  llm/         # LLM / embedder / reranker clients     ── EXTERNAL: vLLM/embeddings/reranker ──
  memory/      # extraction, recall, compression, injection (core logic)
  graph/       # LangGraph state machine
  observability/ # Langfuse
  agent.py     # MemoryAgent — library entrypoint
  api/         # FastAPI wrapper
```

## Status

External integration points (DB, vLLM, embeddings, reranker, Langfuse) are implemented behind
interfaces and marked `# ── EXTERNAL INTEGRATION (TODO: wire up) ──`. They are ready for the
user to wire to live endpoints via `.env`.
