# chat-memory

A **memory agent for LLM chat**: middleware that gives any chatbot persistent, structured,
multi-type memory across sessions. On every turn it (1) **recalls** relevant long-term memories,
(2) **injects** them into the prompt, (3) **generates** a reply, and (4) **extracts** new
memories worth keeping from the latest exchange.

See **[`CLAUDE.md`](./CLAUDE.md)** for the full architecture, schema, and design rationale.
Building a chat app on top of this service? See **[`INTEGRATION.md`](./INTEGRATION.md)** — the HTTP integration guide (endpoints, data model, code examples, security notes).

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

### On the server (conda)

The server uses **conda**. Create a dedicated, isolated env for this project (keep `base` clean).
The project needs **Python ≥ 3.10** — your base 3.10.18 works, but **3.11 is recommended** for the
langchain/langgraph stack.

```bash
# 1. Create + activate a dedicated conda env (recommended: python 3.11)
conda create -n chat-memory python=3.11 -y
conda activate chat-memory

# 2. Install this project (editable, with dev/test tooling)
cd /opt/chat-memory
pip install -e ".[dev]"
# (optional, only if using in-process embedding/rerank fallbacks)
# pip install -e ".[local]"

# 3. Verify (no services needed for import)
python -c "import chat_memory, langgraph, sqlalchemy, pgvector, fastapi; print('ok')"
pip check

# 4. Configure
cp .env.example .env          # fill in endpoints (vLLM, Postgres, embeddings, reranker, Langfuse)

# 5. Database (Postgres + pgvector must be reachable)
#    NOTE: psql does not understand "+asyncpg" — use a plain postgresql:// URL
psql "postgresql://chat_memory:@localhost:5432/chat_memory" -f sql/schema.sql   # or Alembic (below)

# 6. Run tests (uses fakes — no live services required)
pytest

# 7. Start the API (run from the project root so .env is found)
uvicorn chat_memory.api.main:app --host 0.0.0.0 --port 8000
```

> Reproducibility: once it works, `pip freeze > requirements.lock.txt`; restore with `pip install -r requirements.lock.txt`.
> Production: run under systemd using the env's absolute path, e.g.
> `ExecStart=/home/you/miniconda3/envs/chat-memory/bin/uvicorn chat_memory.api.main:app --host 0.0.0.0 --port 8000 --workers 4`.

### Quick start with Docker (alternative)

Spin up the app **and** a Postgres+pgvector DB together with one command. vLLM / embeddings /
reranker stay external — point the app at them via `.env`.

```bash
cp .env.example .env          # set LLM_BASE_URL / EMBEDDING_* / RERANK_* to your external services
docker compose up --build     # app on :8000; db auto-runs sql/schema.sql on first init
curl localhost:8000/health
```

- DB image: `pgvector/pgvector:pg16` (includes `vector` + `pg_trgm`); `sql/schema.sql` is mounted
  into `docker-entrypoint-initdb.d/`, so the schema is created on the **first** start only.
- The compose `environment` block overrides `DATABASE_URL` to point at the `db` service, so it
  takes precedence over whatever is in `.env`. `.env` itself is **not** baked into the image.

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
