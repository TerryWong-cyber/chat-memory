# CLAUDE.md — chat-memory

> Guidance for Claude Code sessions working on this project. Read this first.
> **All prose in this repo is English. Code, comments, commit messages, and docs are English.**

---

## 0. Development Environment & Workflow (READ FIRST)

- **Edit locally on macOS; run on the Linux server.** Code is authored on the Mac and synced to a Linux server, which is the only place dependencies are installed and the app/tests are executed.
- **Do NOT install dependencies or run the app locally.** Never run `pip install`, `uv sync`, `uv pip`, `pytest`, `alembic`, `uvicorn`, etc. on the Mac — those run on the server. Keep the local machine as dependency-free as possible.
- **Implication for Claude Code sessions:** favor *static correctness* — careful type hints, correct import paths, thorough docstrings/comments, and self-review — because nothing can be smoke-tested on the Mac. Validate logic by reading, not by running. When a change needs verification, tell the user the exact command to run on the server instead of running it here.
- **`pyproject.toml` is the single source of truth for dependencies.** The user installs them on the server.
- **The server manages environments with conda.** Create a dedicated, isolated env for this project (see `README.md`); do not install into `base`. Use conda for the Python interpreter and `pip` for the project's packages.
- **External services run on the server too:** vLLM (OpenAI-compatible LLM), Postgres+pgvector, the embedding server (BGE/Qwen), the reranker server (bge-reranker), and Langfuse. Their endpoints are configured via `.env` and remain `# TODO: wire up` until the user fills them in.

---

## 1. Project Overview

`chat-memory` is a **memory agent for LLM chat**: a middleware layer that gives any chatbot persistent, structured, multi-type memory across sessions. It sits between a user-facing app and an LLM, and on every turn it (1) **recalls** relevant long-term memories, (2) **injects** them into the prompt, (3) **generates** a response, and (4) **extracts** new memories worth keeping from the latest exchange.

It is **not** a chatbot UI itself. It exposes a Python library (imported into another LangChain/LangGraph pipeline) **and** a thin FastAPI HTTP wrapper.

### Confirmed design decisions (do not re-litigate unless asked)

| Concern | Decision |
|---|---|
| Persistence | **PostgreSQL + pgvector** (single DB for vectors, structured fields, and keyword search) |
| LLM | **Local open-source LLM** (Qwen2.5 / Gemma) served via **vLLM** with an **OpenAI-compatible** API |
| Embeddings | **Local embeddings** — BGE (`bge-large`) or Qwen-embedding |
| Reranker | **Local bge-reranker** (cross-encoder) |
| Interface | **Both**: core Python library + thin FastAPI wrapper |
| Recall stages | Weighted Final Score → **threshold filter** → **cross-encoder rerank** → **adaptive re-retrieval** |
| Observability | **Langfuse** tracing |
| Orchestration | **LangGraph** (state machine) + **LangChain** primitives |

---

## 2. Tech Stack & Versions

Target Python **3.10+** (3.11 recommended for the langchain/langgraph stack).

| Layer | Package |
|---|---|
| Orchestration | `langgraph`, `langchain`, `langchain-core` |
| LLM client | `langchain-openai` pointed at vLLM's `/v1` (OpenAI-compatible) |
| Embeddings | `langchain-community` `HuggingFaceEmbeddings` **or** OpenAI-compatible embedding endpoint |
| Reranker | local cross-encoder (bge-reranker-v2-m3), served via Text Embeddings Inference (TEI) `/rerank` or in-process |
| DB driver | `sqlalchemy[asyncio]` + `asyncpg` |
| Vector | `pgvector` (extension + `pgvector` python lib for SQLAlchemy) |
| Config | `pydantic-settings` |
| Observability | `langfuse` (+ `langfuse.langchain.CallbackHandler`) |
| API | `fastapi`, `uvicorn` |
| Migrations | `alembic` |
| Tests | `pytest`, `pytest-asyncio` |

---

## 3. High-Level Architecture

### 3.1 The chat turn as a LangGraph

Every call to `MemoryAgent.chat(user_id, session_id, user_message)` runs a LangGraph state machine:

```
                        ┌──────────────┐
 START ────────────────►│   recall     │  hybrid retrieve → score → threshold filter
                        └──────┬───────┘  → cross-encoder rerank → (maybe) re-retrieval
                               │
                        ┌──────▼───────┐
                        │ compose_prompt│  build prompt: system + injected memory + short-term window
                        └──────┬───────┘
                        ┌──────▼───────┐
                        │   generate   │  LLM call (vLLM, OpenAI-compatible)
                        └──────┬───────┘
                        ┌──────▼───────┐
                        │   extract    │  judge worth-saving → extract → dedup → upsert long-term
                        └──────┬───────┘
                        ┌──────▼───────┐
                        │ update_stm   │  append to short-term window; if over threshold → compress
                        └──────┬───────┘
                               ▼
                              END  → return {reply, recalled_memory_ids, new_memory_ids}
```

`compose_prompt` consumes **both** recalled long-term memory **and** the short-term window+summary. `extract` may feed the compression summary. Nodes are defined in `src/chat_memory/graph/`.

### 3.2 Data flow summary

```
user message
   │
   ├──► recall ──► recalled memories (ranked) ──┐
   │                                            ├──► prompt ──► LLM ──► reply
   ├──► short-term window + summary ────────────┘            │
   │                                                         ▼
   └──► (latest exchange) ──► extract ──► long-term DB
                              short-term window grows ──► compress if over threshold
```

---

## 4. Memory Model & Schema

### 4.1 Memory types

Four long-term memory types. Each has free-text `content` **and** a type-specific `structured_data` block.

| Type | What it captures | Example |
|---|---|---|
| `user_profile` | Identity, role, expertise, background, demographics the user volunteers | "Senior backend engineer, timezone UTC+8, primary language Python" |
| `preference` | How the user likes things (response style, formatting, tooling, tone) | "Prefers terse answers; no markdown tables in chat" |
| `project` | What the user is working on (goals, constraints, stack, repo, deadlines) | "Building a RAG eval harness in TS; deadline end of July" |
| `workflow` | How the user works (processes, habits, conventions, methodologies) | "Always write tests before refactoring; commit message style = conventional-commits" |

### 4.2 Memory object schema (Pydantic)

Author in `src/chat_memory/schema/memory.py`. This is the canonical shape everywhere — DB rows, extraction output, and API responses all map to it.

```python
from enum import Enum
from datetime import datetime
from typing import Optional, Any
from pydantic import BaseModel, Field

class MemoryType(str, Enum):
    USER_PROFILE = "user_profile"
    PREFERENCE = "preference"
    PROJECT = "project"
    WORKFLOW = "workflow"

class MemorySource(str, Enum):
    AUTO_EXTRACTED = "auto_extracted"   # inferred by the agent
    USER_EXPLICIT = "user_explicit"      # user said "remember that..."
    SYSTEM_INFERRED = "system_inferred"  # derived from behavior across sessions

class SensitivityLevel(str, Enum):
    NON_SENSITIVE = "non_sensitive"
    PERSONAL = "personal"        # personal but allowed; gated before reuse
    SENSITIVE = "sensitive"      # never persisted unless explicitly authorized
    RESTRICTED = "restricted"    # never persisted (PII/secrets/credentials)

class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"    # replaced by a newer version
    ARCHIVED = "archived"

class Memory(BaseModel):
    id: str
    user_id: str
    session_id: Optional[str] = None          # origin session

    # classification
    type: MemoryType
    category: Optional[str] = None            # fine-grained subtype, e.g. "language", "deadline"
    content: str                              # the canonical statement, e.g. "User prefers Python 3.12"
    structured_data: dict[str, Any] = {}      # type-specific fields (see below)

    # retrieval aids
    keywords: list[str] = []                  # for keyword search + filtering

    # provenance
    source: MemorySource

    # ── extraction quality dimensions (each 0.0–1.0) ──
    importance: float = Field(default=0.5, ge=0.0, le=1.0)   # significance to user goals/identity
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)   # how certain the extracted fact is
    stability: float = Field(default=0.5, ge=0.0, le=1.0)    # how durable vs ephemeral the fact is
    reuse_value: float = Field(default=0.5, ge=0.0, le=1.0)  # likely cross-session utility
    sensitivity: SensitivityLevel = SensitivityLevel.NON_SENSITIVE

    # lifecycle / linking
    status: MemoryStatus = MemoryStatus.ACTIVE
    version: int = 1
    supersedes: Optional[str] = None          # id of the memory this one replaces

    # access stats (feed recency/frequency scoring)
    access_count: int = 0
    last_accessed_at: Optional[datetime] = None

    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None     # optional TTL; some memories decay

    # content_vector is DB-only; never materialized in the Pydantic model over the wire
```

`structured_data` per type (document these as the canonical sub-schemas):

```python
# user_profile
{"name": str?, "role": str?, "domain_expertise": [str], "primary_language": str?,
 "timezone": str?, "languages": [str], "seniority": str?}

# preference
{"preference_key": str, "preference_value": str, "scope": "global"|"project"|"session"}

# project
{"project_name": str, "goal": str, "stack": [str], "repo": str?,
 "constraints": [str], "status": "planning"|"active"|"paused"|"done", "deadline": str?}

# workflow
{"workflow_name": str, "trigger": str?, "steps": [str], "tools": [str], "conventions": [str]}
```

### 4.3 Short-term vs long-term memory

| | Short-term memory | Long-term memory |
|---|---|---|
| Scope | One session | Across all sessions (per `user_id`) |
| Lives in | Conversation window + rolling summary (in `sessions` table) | `memories` table (structured + vectorized) |
| Lifecycle | Compressed when token/count threshold exceeded | Persisted, decayable, supersedeable |
| Form | Raw recent messages + an LLM summary of older ones | Typed `Memory` objects |

Short-term memory is **not** typed. It is the raw transcript (recent N messages) plus a rolling `summary` of everything older. Compression (§7) folds old messages into the summary so the window stays bounded.

### 4.4 Episodic (medium-term) memory

Long-term memory has two **tiers** (`Memory.tier`): `long_term` (durable, time-independent — the default) and `episodic` (time-bound events / temporary state, with `event_time` + `expires_at`). This bridges the gap between "permanent profile facts" and "single-session chatter" — e.g. "user ate ice cream today" survives across sessions for a few days, then auto-expires.

- **Extraction**: the worth-saving gate branches by tier — episodic uses a lower, *stability-agnostic* threshold (`EPISODIC_SAVE_THRESHOLD`, default 0.40) and sets `event_time` + `expires_at` (= event_time + `EPISODIC_DEFAULT_TTL_DAYS`).
- **Recall**: episodic memories weight `recency` heavily (0.30) on a short half-life (`EPISODIC_RECENCY_HALF_LIFE_DAYS`, default 7); `recency_score` anchors on `event_time`.
- **Injection**: episodic memories render under a `## Recent Context` block, each prefixed with its date so the model treats them as time-bound, not current.
- **Cleanup**: `scripts/expire.py` (cron/systemd) archives rows past `expires_at` via `MemoryAgent.expire_due()`.

---

## 5. Memory Extraction

Author in `src/chat_memory/memory/extraction.py`. Triggered by the `extract` node.

### 5.1 Multi-dimensional "worth-saving" judgment

For every candidate fact, the extractor LLM returns dimension scores plus a decision. Dimensions:

| Dimension | Question it answers | Notes |
|---|---|---|
| **Stability** | Is this durable, or a one-off state? | "I use Python" = high; "I'm tired today" = low |
| **Reuse value** | Will this help future conversations? | Cross-session utility |
| **User-explicit** | Did the user ask to remember it? | **Hard signal**: phrases like "remember that…", "note that…" → near-auto-save |
| **Non-sensitive** | Free of PII/secrets? | **Hard gate**: `sensitivity` ∈ {SENSITIVE, RESTRICTED} → never persist |
| **Importance** | How significant to the user's goals/identity? | |
| **Novelty** | Not already captured? | Checked against existing memories (dedup, §5.3) |
| **Specificity** | Concrete enough to be useful? | Vague → low score |
| **Factuality** | A stated fact, not speculation? | Inferences get lower confidence |

### 5.2 Decision logic

```
1. sensitivity == SENSITIVE or RESTRICTED        → NEVER SAVE (drop)
2. source == USER_EXPLICIT and sensitivity OK     → ALWAYS SAVE (override low scores)
3. otherwise: weighted score ≥ save_threshold     → SAVE
        score = 0.30*importance + 0.25*reuse_value + 0.20*stability
              + 0.15*specificity + 0.10*factuality
   (weights configurable; default save_threshold = 0.55)
```

### 5.3 Extraction output & dedup

The extractor returns zero or more candidate `Memory` objects (typed, with `structured_data`, keywords, and dimension scores). Before upsert:

- **Dedup / supersede (retrieval + LLM judge)**: embed each candidate, RETRIEVE similar existing active memories (same `user_id`+`type`, cosine ≥ `dedup_candidate_threshold`, default 0.60), then an LLM CLASSIFIES the relationship vs each candidate (most-similar-first):
  - **update** (same attribute, new value, e.g. dark→light theme) → `SUPERSEDE`: new `Memory` with `version+1`, `supersedes=<old_id>`, old marked `SUPERSEDED`.
  - **redundant** (same info restated) → DROP the new, bump the old's `access_count`.
  - **distinct** (different fact) → KEEP BOTH (store the new).
  - Vector similarity alone can't separate "same fact, new value" from "related but different", so the LLM decides. `DEDUP_LLM_ENABLED=false` falls back to cosine-only supersede at `dedup_threshold`.
- Respect `sensitivity` gating one final time.

### 5.4 Extraction prompt skeleton

Keep this in `src/chat_memory/memory/prompts/extraction.py` as a template (Langfuse prompt management is optional, §11).

```
You are a memory extraction module for a chat assistant.
Given the recent exchange, extract durable facts worth remembering long-term.

For EACH candidate fact, return JSON:
{
  "should_save": bool,
  "type": "user_profile" | "preference" | "project" | "workflow",
  "category": str,
  "content": str,                 // canonical, self-contained statement
  "structured_data": {...},        // per-type schema (see §4.2)
  "keywords": [str],
  "source": "auto_extracted" | "user_explicit",
  "sensitivity": "non_sensitive" | "personal" | "sensitive" | "restricted",
  "importance": 0.0-1.0, "confidence": 0.0-1.0, "stability": 0.0-1.0,
  "reuse_value": 0.0-1.0
}

Rules:
- NEVER extract secrets, credentials, or sensitive PII (set sensitivity="restricted").
- If the user explicitly asked to remember something, set source="user_explicit".
- Prefer specific, durable facts over transient chatter.
- Return [] if nothing is worth saving.
```

---

## 6. Storage Layer

Author in `src/chat_memory/storage/`. **All DB access is behind this layer** so the rest of the system never touches SQL directly.

### 6.1 SQL schema (`sql/schema.sql`, also produced via Alembic)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;   -- trigram similarity for fuzzy keyword match

-- ─────────────────────────────────────────────────────────────
-- Long-term memories
-- ─────────────────────────────────────────────────────────────
CREATE TABLE memories (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         TEXT NOT NULL,
    session_id      TEXT,

    type            TEXT NOT NULL CHECK (type IN ('user_profile','preference','project','workflow')),
    category        TEXT,
    content         TEXT NOT NULL,
    content_vector  vector(1024),                 -- ── DIM MUST MATCH embedding model (§11) ──
    structured_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    keywords        TEXT[] NOT NULL DEFAULT '{}',

    source          TEXT NOT NULL CHECK (source IN ('auto_extracted','user_explicit','system_inferred')),
    importance      DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    confidence      DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0 AND 1),
    stability       DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    reuse_value     DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    sensitivity     TEXT NOT NULL DEFAULT 'non_sensitive',

    status          TEXT NOT NULL DEFAULT 'active',   -- active | superseded | archived
    version         INT NOT NULL DEFAULT 1,
    supersedes      UUID REFERENCES memories(id),

    access_count    INT NOT NULL DEFAULT 0,
    last_accessed_at TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at      TIMESTAMPTZ
);

-- Full-text column for keyword search (content + keywords combined)
ALTER TABLE memories ADD COLUMN tsv tsvector
    GENERATED ALWAYS AS (
        setweight(to_tsvector('simple', coalesce(content, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(array_to_string(keywords, ' '), '')), 'B')
    ) STORED;

-- ── Indexes ──
CREATE INDEX idx_mem_user        ON memories(user_id);
CREATE INDEX idx_mem_user_type   ON memories(user_id, type);
CREATE INDEX idx_mem_user_status ON memories(user_id, status);
CREATE INDEX idx_mem_vec         ON memories USING hnsw (content_vector vector_cosine_ops);
CREATE INDEX idx_mem_tsv         ON memories USING gin(tsv);
CREATE INDEX idx_mem_keywords    ON memories USING gin(keywords);
CREATE INDEX idx_mem_trgm        ON memories USING gin (content gin_trgm_ops);
CREATE INDEX idx_mem_expires     ON memories(expires_at) WHERE expires_at IS NOT NULL;

-- ─────────────────────────────────────────────────────────────
-- Sessions / short-term memory
-- ─────────────────────────────────────────────────────────────
CREATE TABLE sessions (
    id             TEXT PRIMARY KEY,             -- session_id
    user_id        TEXT NOT NULL,
    summary        TEXT,                         -- rolling compressed summary of old messages
    messages       JSONB NOT NULL DEFAULT '[]',  -- recent raw messages (the window)
    token_count    INT NOT NULL DEFAULT 0,
    message_count  INT NOT NULL DEFAULT 0,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_sessions_user ON sessions(user_id);
```

> **Note on `vector(1024)`**: the dimension is hardcoded in DDL. It MUST equal the chosen embedding model's output dim (BGE-large-zh/en = 1024; BGE-base = 768; Qwen3-embedding = 1024/4096). Make this a single config value (`EMBEDDING_DIM`) and keep DDL + config in sync. **When you change the embedding model, you must re-embed all rows and change the column type.**

> **Note on Chinese keyword search**: handled in `chat_memory/text.py` (`tokenize`). Extraction
> augments `keywords` with segmented content tokens, and recall segments the query — both use
> **jieba** (`[zh]` extra) with a per-CJK-char fallback, so `tsv`/`plainto_tsquery('simple', …)`
> match per Chinese word. Extraction also **preserves the user's language** (Chinese stays Chinese).

### 6.2 Store interfaces (`storage/memory_store.py`)

```python
class MemoryStore:
    async def upsert(self, memory: Memory) -> Memory: ...
    async def supersedes(self, old_id: str, new: Memory) -> Memory: ...
    async def search_semantic(self, user_id, query_vec, top_k, types=None) -> list[Memory]: ...
    async def search_keyword(self, user_id, query, top_k, types=None) -> list[tuple[Memory, float]]: ...  # bm25/ts_rank
    async def find_near_duplicate(self, user_id, type, vec, threshold) -> Memory | None: ...
    async def touch(self, memory_id: str) -> None: ...   # bump access_count + last_accessed_at
    async def expire_due(self) -> int: ...               # mark/archive expired rows
```

`SessionStore` (`storage/session_store.py`): `get`, `save`, `append_messages`, `set_summary`.

---

## 7. Short-term Memory & Context Compression

Author in `src/chat_memory/memory/compression.py`.

- **Trigger**: after appending a turn, if `token_count > SHORT_TERM_MAX_TOKENS` **or** `message_count > SHORT_TERM_MAX_MESSAGES` → compress.
- **Compression**: keep the `COMPRESSION_KEEP_RECENT` most recent messages verbatim; summarize the older ones into the rolling `summary` (LLM call, append-style — the new summary incorporates the old summary + older messages).
- **Summary → long-term bridge**: a compression summary is also a good source for long-term extraction (cheap place to catch durable facts that individual turns missed). Optionally run extraction on the dropped messages during compression.
- **Token counting**: use the embedding model's tokenizer or `tiktoken`-equivalent; keep it pluggable.

---

## 8. Memory Recall

Author in `src/chat_memory/memory/recall.py`. This is the most algorithm-heavy module. Pipeline:

```
query + user_id + (types?)
   │
   1. HYBRID RETRIEVAL (parallel, union pool ~3×top_k each)
      ├── semantic: pgvector HNSW cosine   → list[Memory]
      └── keyword:  ts_rank + trigram      → list[(Memory, kw_score)]
   │
   2. SCORE  →  Final Score per candidate (§8.1), merge & dedup by id
   │
   3. THRESHOLD FILTER  → drop Final Score < SCORE_THRESHOLD
   │
   4. CROSS-ENCODER RERANK (bge-reranker) on (query, content) → resort
   │
   5. ADAPTIVE RE-RETRIEVAL: if survivors < RE_RETRIEVE_MIN_RESULTS
        → LLM reformulates query (synonyms / HyDE) → go to step 1 (≤ RE_RETRIEVE_MAX_ATTEMPTS)
        → merge new results, re-score, re-filter
   │
   6. TAKE FINAL_K, touch() each (bump access stats) → return ranked list
```

### 8.1 Final Score (default weights, all configurable)

```
Final Score = 0.6 * semantic_similarity      # cosine in [0,1]
            + 0.2 * keyword_match            # normalized bm25/overlap in [0,1]
            + 0.1 * recency                  # exp(-age_days / RECENCY_HALF_LIFE_DAYS)
            + 0.1 * importance               # stored field in [0,1]
```

Normalization rules (each term clamped to [0,1]):
- `semantic_similarity`: `max(0, cosine_sim)` (cosine can be negative; clamp).
- `keyword_match`: max-normalize the raw BM25/`ts_rank` scores of the candidate set for this query → `score / max_score`. Falls back to keyword-set Jaccard if no FTS hits.
- `recency`: `exp(-age_days / RECENCY_HALF_LIFE_DAYS)`, default half-life 30 days. `age_days` from `updated_at` (or `created_at`).
- `importance`: stored field. Use `max(importance, stability)` if you want durability to lift recall.

Which search path is used is **scene-dependent** (the spec calls this out):
- **Semantic-led**: factual/semantic questions (default; semantic weight dominant).
- **Keyword-led**: exact names, identifiers, code symbols, dates → raise keyword weight (or keyword-only). Detect via a cheap heuristic (contains quotes, CamelCase tokens, dates, code ticks) or a tiny classifier. Make weights a per-query override, not a global constant.

Expose `recall(query, user_id, *, types=None, weight_profile="default"|"keyword_led"|"semantic_only")`.

### 8.2 Reranker integration

Cross-encoder rerank runs on `(query, memory.content)` pairs after threshold filtering. Serve `bge-reranker-v2-m3` locally via a Text Embeddings Inference (TEI) `/rerank` endpoint or run in-process. The final ordering **after rerank** is what gets injected. Rerank is toggleable (`RERANK_ENABLED`).

### 8.3 Adaptive re-retrieval

Only triggers when the filtered survivor set is smaller than `RE_RETRIEVE_MIN_RESULTS` (default 2). The LLM produces 1 reformulated query (synonyms, or HyDE: "generate a hypothetical ideal memory, embed it"). Re-run hybrid retrieval, merge by id, re-score, re-filter, re-rerank. Cap attempts at `RE_RETRIEVE_MAX_ATTEMPTS` (default 1) to bound latency/cost.

---

## 9. Prompt Injection

Author in `src/chat_memory/memory/injection.py`.

Build the prompt the LLM actually sees. Structure:

```
<system>
You are a helpful assistant with persistent memory. Use the provided memory
only if relevant; do not over-rely on it.
</system>

<memory>
## User Profile
- {user_profile items}
## Preferences
- {preference items}
## Active Projects
- {project items}
## Working Style
- {workflow items}
</memory>

<conversation_summary>          # only if a short-term summary exists
{rolling summary}
</conversation_summary>

<messages>                      # short-term window, verbatim
...recent turns...
</messages>
```

Rules:
- **Group by type**, dedup near-identical statements, and cap total memory tokens at `INJECTION_MAX_TOKENS` (budget-aware truncation: prefer higher Final Score and `preference`/`user_profile` which are high-leverage).
- Prefer `structured_data` short forms over raw `content` when available (e.g. `primary_language: Python`).
- Only inject memories with `sensitivity != RESTRICTED` (and gate `PERSONAL` per policy).
- Never reveal memory internals (ids) to the end user; ids are for the caller's bookkeeping only.

---

## 10. LangGraph State & Nodes

`src/chat_memory/graph/state.py`:

```python
from typing import TypedDict, Any

class ChatState(TypedDict):
    user_id: str
    session_id: str
    user_message: str
    short_term_messages: list[dict]      # the window
    short_term_summary: str | None
    recalled_memories: list[dict]        # ranked Memory dicts
    reply: str | None
    new_memory_ids: list[str]
    recalled_memory_ids: list[str]
    meta: dict[str, Any]                 # traces, timing, decisions
```

Nodes live in `graph/nodes.py`; `graph/builder.py` wires edges (linear here, but `update_stm` is a conditional node that branches to `compress` or `END`). Wrap the runnable graph with the Langfuse callback handler (§11).

---

## 11. Configuration & External Integrations

> **Everything that talks to an outside system (DB, LLM, embeddings, reranker, Langfuse) is behind a client in `src/chat_memory/llm/` or `src/chat_memory/storage/` and is configured via env. The user will wire up real endpoints/credentials later. Each integration point is marked `# ── EXTERNAL INTEGRATION (TODO: wire up) ──`.**

### 11.1 `.env.example`

```dotenv
# ── PostgreSQL + pgvector ───────────────────────────────────
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=chat_memory
POSTGRES_USER=chat_memory
POSTGRES_PASSWORD=
DATABASE_URL=postgresql+asyncpg://chat_memory:@localhost:5432/chat_memory

# ── LLM (vLLM, OpenAI-compatible) ───────────────────────────
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
LLM_BASE_URL=http://localhost:8000/v1      # vLLM server /v1
LLM_API_KEY=EMPTY                          # vLLM usually ignores; OpenAI client requires a value
LLM_MODEL=Qwen2.5-7B-Instruct              # or gemma-2-9b-it
LLM_TEMPERATURE=0.3
LLM_MAX_TOKENS=2048
LLM_REQUEST_TIMEOUT=60

# ── Embeddings (BGE / Qwen-embedding, OpenAI-compatible) ────
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
EMBEDDING_BASE_URL=http://localhost:8001/v1
EMBEDDING_API_KEY=EMPTY
EMBEDDING_MODEL=bge-large-en-v1.5          # or Qwen3-Embedding-0.6B
EMBEDDING_DIM=1024                         # MUST match sql/schema.sql vector(N) and the model

# ── Reranker (bge-reranker, local) ──────────────────────────
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
RERANK_ENABLED=true
RERANK_BASE_URL=http://localhost:8002      # TEI /rerank endpoint, or in-process
RERANKER_MODEL=bge-reranker-v2-m3

# ── Langfuse observability ──────────────────────────────────
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=http://localhost:3000

# ── Recall ──────────────────────────────────────────────────
RECALL_TOP_K=10                  # candidates from each retrieval path
RECALL_FINAL_K=5                 # injected after rerank
SCORE_WEIGHT_SEMANTIC=0.6
SCORE_WEIGHT_KEYWORD=0.2
SCORE_WEIGHT_RECENCY=0.1
SCORE_WEIGHT_IMPORTANCE=0.1
SCORE_THRESHOLD=0.35             # drop below this Final Score
RECENCY_HALF_LIFE_DAYS=30
RERANK_TOP_N=5
RE_RETRIEVE_ENABLED=true
RE_RETRIEVE_MIN_RESULTS=2
RE_RETRIEVE_MAX_ATTEMPTS=1

# ── Short-term / compression ────────────────────────────────
SHORT_TERM_MAX_TOKENS=6000
SHORT_TERM_MAX_MESSAGES=20
COMPRESSION_KEEP_RECENT=6

# ── Extraction ──────────────────────────────────────────────
EXTRACTION_ENABLED=true
SAVE_THRESHOLD=0.55
DEDUP_THRESHOLD=0.90
```

### 11.2 Client modules (the integration points)

`src/chat_memory/llm/llm_client.py` — wrap vLLM as an OpenAI-compatible ChatOpenAI:

```python
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
# Real endpoint/credentials come from env (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).
from langchain_openai import ChatOpenAI
from ..config import settings

def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=settings.LLM_BASE_URL,     # vLLM /v1
        api_key=settings.LLM_API_KEY,       # required by the client even if vLLM ignores it
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.LLM_REQUEST_TIMEOUT,
    )
```

`src/chat_memory/llm/embedder.py`:

```python
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
# Option A: OpenAI-compatible embedding server (Infinity/TEI/vLLM) -> OpenAIEmbeddings(base_url=...)
# Option B: in-process -> HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
# Pick A or B in config. `EMBEDDING_DIM` must match the chosen model AND the DB vector column.

async def embed(text: str) -> list[float]: ...        # single
async def embed_batch(texts: list[str]) -> list[list[float]]: ...
```

`src/chat_memory/llm/reranker.py`:

```python
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
# Cross-encoder rerank. Serve bge-reranker-v2-m3 via a TEI /rerank endpoint,
# or load CrossEncoder("BAAI/bge-reranker-v2-m3") in-process.
async def rerank(query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]: ...
# returns [(original_index, relevance_score), ...] sorted desc
```

`src/chat_memory/storage/db.py`:

```python
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from ..config import settings

engine = create_async_engine(settings.DATABASE_URL, pool_pre_ping=True)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)
```

### 11.3 Langfuse

`src/chat_memory/observability/langfuse.py`. Use the LangChain integration so every LLM/embedding/retrieval call is traced automatically:

```python
# ── EXTERNAL INTEGRATION (TODO: wire up) ──
from langfuse.langchain import CallbackHandler  # langfuse v3 SDK

def get_langfuse_handler(user_id: str | None = None, session_id: str | None = None):
    return CallbackHandler(user_id=user_id, session_id=session_id, trace_name="chat-memory")
# Pass as config={"callbacks": [handler]} when invoking the LangGraph.
```

Optionally host extraction/recall prompts in Langfuse Prompt Management and fetch them by name (gives versioned prompts without redeploy).

---

## 12. API Surface

### 12.1 Python library (`src/chat_memory/__init__.py`)

```python
from chat_memory import MemoryAgent
agent = MemoryAgent()                          # wires clients from env
result = await agent.chat(
    user_id="u1",
    session_id="s1",                            # omit/None to start a new session
    user_message="What did we decide about the auth approach?",
)
# result.reply: str
# result.recalled_memory_ids: list[str]
# result.new_memory_ids: list[str]
```

Also expose: `agent.recall(query, user_id, ...)`, `agent.add_memory(...)` (manual/explicit), `agent.list_memories(user_id, type=...)`, `agent.forget(memory_id)` / `forget(user_id, query=...)`.

### 12.2 FastAPI wrapper (`src/chat_memory/api/main.py`)

```
POST /chat                 { user_id, session_id?, message } -> { reply, session_id, recalled, new }
POST /memories             { ...Memory fields }              -> { id }            # explicit add
GET  /memories             ?user_id=&type=                    -> [Memory]
DELETE /memories/{id}                                          -> { ok }            # archive
POST /memories/recall      { user_id, query, types? }         -> [Memory]          # debug
GET  /health                                                  -> { status }
```

Run: `uvicorn chat_memory.api.main:app --reload`.

---

## 13. Project Structure

```
chat-memory/
├── CLAUDE.md
├── README.md
├── pyproject.toml                 # deps: langgraph, langchain, langchain-openai,
│                                  #       sqlalchemy[asyncio], asyncpg, pgvector,
│                                  #       pydantic-settings, langfuse, fastapi, uvicorn
├── .env.example
├── alembic.ini
├── alembic/versions/
├── sql/schema.sql
├── src/chat_memory/
│   ├── __init__.py                # exports MemoryAgent
│   ├── config.py                  # pydantic-settings (loads .env)
│   ├── schema/
│   │   ├── memory.py              # Memory, MemoryType, MemorySource, SensitivityLevel, ...
│   │   └── session.py
│   ├── models/                    # SQLAlchemy ORM models (mirror sql/schema.sql)
│   │   ├── memory.py
│   │   └── session.py
│   ├── llm/                       # ── EXTERNAL INTEGRATION POINTS ──
│   │   ├── llm_client.py          # vLLM (OpenAI-compatible)
│   │   ├── embedder.py            # BGE / Qwen-embedding
│   │   └── reranker.py            # bge-reranker
│   ├── storage/                   # ── EXTERNAL INTEGRATION POINT (DB) ──
│   │   ├── db.py
│   │   ├── memory_store.py
│   │   └── session_store.py
│   ├── memory/
│   │   ├── extraction.py          # worth-saving judgment + extract + dedup/supersede
│   │   ├── recall.py              # hybrid retrieve -> score -> filter -> rerank -> re-retrieve
│   │   ├── compression.py         # short-term context compression
│   │   ├── injection.py           # prompt building / memory injection
│   │   ├── dedup.py
│   │   └── prompts/
│   │       └── extraction.py
│   ├── graph/
│   │   ├── state.py               # ChatState TypedDict
│   │   ├── nodes.py               # recall/compose_prompt/generate/extract/update_stm
│   │   └── builder.py             # wires the LangGraph
│   ├── observability/
│   │   └── langfuse.py
│   ├── agent.py                   # MemoryAgent — the library entrypoint
│   └── api/
│       └── main.py                # FastAPI wrapper
├── tests/
│   ├── test_extraction.py
│   ├── test_recall.py
│   ├── test_compression.py
│   └── test_graph_e2e.py
└── scripts/
    └── seed.py                    # sample memories for local dev
```

---

## 14. Coding Conventions (for Claude Code sessions)

- **Language**: all code, comments, commit messages, and docs are **English**.
- **Async everywhere**: DB and LLM calls are `async`. Don't mix blocking calls in the hot path.
- **No raw SQL outside `storage/`**: the rest of the code calls store methods. Keep ORM models and `sql/schema.sql` in sync; schema is source of truth, migrations generated via Alembic.
- **Single source of truth for embedding dim**: `EMBEDDING_DIM` config, `sql/schema.sql` `vector(N)`, and the embedding client must all agree. Assert it at startup.
- **Config via env + pydantic-settings**: no hardcoded endpoints/credentials. Every external system is `# ── EXTERNAL INTEGRATION (TODO: wire up) ──`.
- **Isolation by `user_id`**: every store query filters `WHERE user_id = :uid AND status = 'active'`. No cross-user leaks.
- **Sensitivity gating is mandatory**: never persist `RESTRICTED`; never inject `RESTRICTED`; gate `PERSONAL`. Add a test for each.
- **Weights/thresholds are config, not magic numbers**: scoring, save, dedup, recall thresholds all live in `.env` / settings.
- **Langfuse traces on by default**: every graph invocation carries a handler with `user_id` + `session_id`.
- **Tests**: prefer dependency-injected stores/clients with fake implementations so logic is testable without vLLM/Postgres.

---

## 15. Build Order (suggested)

1. `config.py` + `.env.example` + `schema/` (types are the contract).
2. `sql/schema.sql` + Alembic baseline + `models/` + `storage/db.py`.
3. `storage/memory_store.py` + `session_store.py` (with fakes for tests).
4. `llm/` clients (vLLM, embeddings, reranker) behind interfaces.
5. `memory/extraction.py`, `memory/recall.py`, `memory/compression.py`, `memory/injection.py` — unit-test each with fakes.
6. `graph/` — wire nodes, run e2e test with fakes.
7. `observability/langfuse.py`.
8. `agent.py` (library) then `api/main.py` (FastAPI).
9. Replace fakes with real endpoints (`# TODO: wire up`), end-to-end against live vLLM + Postgres.

---

## 16. Open Questions (confirm with user before implementing)

1. **Embedding server shape** — OpenAI-compatible HTTP (Infinity/TEI/vLLM) vs in-process `HuggingFaceEmbeddings`? Affects `embedder.py` only; default to OpenAI-compatible for parity with vLLM.
2. **Reranker hosting** — TEI `/rerank` HTTP vs in-process `CrossEncoder`? Affects `reranker.py` only.
3. **Chinese tokenizer for keyword search** — `zhparser` PG extension vs Python `jieba` pre-tokenization into `keywords`? Recommend `jieba` pre-tokenization (simpler, mixed-language safe).
4. **Multi-tenancy beyond `user_id`** — do we need an `org_id`/`tenant_id` layer for B2B, or is `user_id`-only scoping enough for now?
5. **Memory decay/forgetting** — should `expires_at`/low-importance memories be auto-archived by a job, or only deleted on explicit user request?
6. **Langfuse Prompt Management** — host extraction/recall prompts there, or keep them as code templates for now?
```
