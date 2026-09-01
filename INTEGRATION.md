# chat-memory — Integration Guide

`chat-memory` is a **memory service for LLM chat**. You send it a user's message; it returns the
assistant reply **and** silently takes care of long-term memory: recalling what's relevant,
injecting it into the prompt, and extracting new facts worth keeping. This doc is everything a
separate application needs to integrate with it over HTTP.

> Status: v0.1. The HTTP API is stable in shape; field additions may happen. No breaking changes
> are expected to the endpoints listed here.

---

## 1. What you get / what you don't have to do

- **You don't** manage recall, prompt injection, context compression, or memory extraction — all
  automatic inside one `POST /chat` call.
- **You do** supply a stable `user_id` and a `session_id` per conversation, send the user's
  message, and render the `reply`.
- Memory is **per-user** (isolated across users) and persists across sessions. Short-term context
  (recent turns + rolling summary) is **per-session**.

---

## 2. Service access

| | |
|---|---|
| Transport | HTTP / JSON |
| Base URL | `http://<host>:8000` (the deployed service; your ops sets the host/port) |
| Content-Type | **`application/json`** on all request bodies (required — else HTTP 422) |
| Auth | **None built-in.** See §6 (Security) — you must put it behind your own authenticated gateway. |

Health check:

```bash
curl http://<host>:8000/health
# {"status":"ok"}
```

---

## 3. Core concepts

- **`user_id`** (required) — your application's user identifier. **All** memory is scoped to it.
  Use one stable id per real user.
- **`session_id`** (optional on `/chat`) — a conversation id.
  - Omit it (or send `null`) to start a new conversation; the service creates one and returns it.
  - Reuse the same `session_id` to continue a conversation (its short-term window is kept).
  - **Tip:** generate the conversation id on your side and pass it as `session_id`, so your
    conversation ↔ chat-memory session maps 1:1.
- **Tiers** (automatic): memories are either `long_term` (durable facts: preferences, profile,
  projects) or `episodic` (time-bound events with a TTL, e.g. "ate ice cream today"). You don't
  choose this — the service decides during extraction.
- **Auto-extraction:** every `/chat` turn, the service judges whether anything is worth saving and
  persists it. `new_memory_ids` tells you what (if anything) got saved that turn.
- **Sensitivity:** secrets / credentials / sensitive PII are **never stored**. You can rely on that.
- **Multilingual:** content/keywords are stored in the user's own language (Chinese input stays
  Chinese), and recall works across languages (embeddings + segmented keyword search).
- **No streaming yet:** `POST /chat` returns the full reply once complete (see Latency).

---

## 4. API reference

### 4.1 `POST /chat` — one chat turn (the main call)

Runs: recall → inject → generate → extract → update short-term (compress if needed).

**Request**
```json
{
  "user_id": "u_123",
  "message": "remember I prefer terse answers",
  "session_id": "conv_abc"
}
```
| Field | Type | Required | Notes |
|---|---|---|---|
| `user_id` | string | yes | scopes all memory |
| `message` | string | yes | the user's message |
| `session_id` | string | no | omit/null to start a new conversation |

**Response** `200`
```json
{
  "reply": "Noted.",
  "session_id": "conv_abc",
  "recalled_memory_ids": ["f8218868-…", "64a4f593-…"],
  "new_memory_ids": ["fc36ff2e-…"]
}
```
| Field | Meaning |
|---|---|
| `reply` | the assistant's text — render this to the user |
| `session_id` | the conversation id (echoed; save it on new conversations) |
| `recalled_memory_ids` | memories injected into the prompt this turn (often empty on first turns) |
| `new_memory_ids` | memories auto-saved from this turn (often empty if nothing was worth keeping) |

---

### 4.2 `POST /memories` — add a memory explicitly

Use for a "remember this" button or to seed profile/preference data. These are stored as
`long_term`, `source = user_explicit`.

**Request**
```json
{
  "user_id": "u_123",
  "type": "preference",
  "content": "User likes dark mode",
  "keywords": ["dark mode", "ui"],
  "structured_data": {"preference_key": "theme", "preference_value": "dark", "scope": "global"},
  "category": "theme",
  "importance": 0.8,
  "sensitivity": "non_sensitive"
}
```
| Field | Type | Required | Default |
|---|---|---|---|
| `user_id` | string | yes | — |
| `type` | enum | yes | — |
| `content` | string | yes | — |
| `category` | string | no | null |
| `structured_data` | object | no | `{}` |
| `keywords` | string[] | no | `[]` |
| `source` | enum | no | `user_explicit` |
| `importance` | number 0–1 | no | `0.7` |
| `sensitivity` | enum | no | `non_sensitive` |

**Response** `200` → the created [`Memory`](#5-data-model) object.

---

### 4.3 `GET /memories` — list a user's memories

Returns **active** memories (not archived/superseded), newest first.

```
GET /memories?user_id=u_123&type=preference&limit=50
```
| Query | Type | Required | Notes |
|---|---|---|---|
| `user_id` | string | yes | |
| `type` | enum | no | filter by one type |
| `limit` | int | no | default 100 |

**Response** `200` → array of [`Memory`](#5-data-model).

---

### 4.4 `DELETE /memories/{memory_id}` — forget (archive)

Soft-delete: marks the memory `archived` so it's no longer recalled.

```
DELETE /memories/f8218868-fbda-4bb0-949a-f701c7ab832d
```
**Response** `200` → `{"ok": true}` · `404` if not found/already archived.

---

### 4.5 `POST /memories/recall` — standalone recall (optional)

Retrieve relevant memories for a query **without** generating a reply. Useful for a "search
memories" feature or debugging.

**Request**
```json
{
  "user_id": "u_123",
  "query": "ui preferences",
  "types": ["preference"],
  "weight_profile": "default"
}
```
| Field | Type | Required | Notes |
|---|---|---|---|
| `user_id` | string | yes | |
| `query` | string | yes | |
| `types` | string[] | no | restrict to given types |
| `weight_profile` | enum | no | `default` \| `keyword_led` (exact names/ids/dates) \| `semantic_only` |

**Response** `200` → array of [`Memory`](#5-data-model), ranked by relevance.

---

## 5. Data model

### Enums
```
type          : "user_profile" | "preference" | "project" | "workflow"
tier          : "long_term" | "episodic"
source        : "auto_extracted" | "user_explicit" | "system_inferred"
sensitivity   : "non_sensitive" | "personal" | "sensitive" | "restricted"
status        : "active" | "superseded" | "archived"
```

### `Memory` object
```jsonc
{
  "id": "f8218868-fbda-4bb0-949a-f701c7ab832d",  // uuid
  "user_id": "u_123",
  "session_id": "conv_abc",                       // origin session, or null
  "type": "preference",
  "tier": "long_term",                            // long_term | episodic
  "category": "response_style",                   // free-form subtype, or null
  "content": "User prefers terse answers",        // canonical, self-contained statement
  "structured_data": { "scope": "global", "preference_key": "response_style", "preference_value": "terse" },
  "keywords": ["terse", "answers", "preferences"],
  "source": "user_explicit",
  "importance": 0.8,  "confidence": 1.0,          // 0.0–1.0 extraction dimensions
  "stability": 1.0,   "reuse_value": 1.0,
  "sensitivity": "non_sensitive",
  "status": "active",
  "version": 1,
  "supersedes": null,                             // id of the memory this replaces, or null
  "access_count": 3,
  "last_accessed_at": "2026-07-20T15:50:00Z",     // ISO 8601, or null
  "created_at": "2026-07-17T15:43:02Z",
  "updated_at": "2026-07-20T15:50:00Z",
  "event_time": null,                             // set for episodic (when it happened)
  "expires_at": null                              // set for episodic (TTL)
}
```

---

## 6. Integration patterns for a chat app

### Per-user isolation & the trust boundary (important)
There is **no auth** in chat-memory, and `user_id` is caller-supplied. Anyone who can reach the
service can read another user's memory by sending their `user_id`.

**Therefore:** never let the browser call chat-memory directly with a user-chosen `user_id`.
Instead, your **backend** authenticates the user and injects `user_id` server-side:

```
browser → your backend (auth) → chat-memory  (user_id set from your session)
```

### Conversation lifecycle
1. User starts a new chat → your backend generates a conversation id (e.g. `conv_abc`).
2. Each user message → `POST /chat {user_id, session_id: "conv_abc", message}` → render `reply`.
3. (Optional) show memory activity: "# memories recalled" from `recalled_memory_ids.length`,
   "remembered N things" from `new_memory_ids.length`.
4. Reopening an old conversation → keep passing the same `session_id`; its short-term window is
   restored from storage.

### Memory management UI (optional)
- **List:** `GET /memories?user_id=…` → show what the system remembers (group by `type`/`tier`).
- **Forget:** `DELETE /memories/{id}` → a "forget this" action per item.
- **Add:** `POST /memories` → a "remember this manually" box.
- **Search:** `POST /memories/recall` → a memory search feature.

### Latency & UX
A `/chat` turn performs **up to three LLM calls** (generate + extract + an optional dedup judgment
when a new fact resembles an existing one) plus DB I/O — expect roughly **1–6 seconds**. Show a
loading state. (Streaming is not available yet — the reply arrives whole.)

### Error handling
| Status | Meaning | What to do |
|---|---|---|
| `200` | success | — |
| `422` | bad JSON / missing required field / wrong Content-Type | fix the request body; ensure `Content-Type: application/json` |
| `404` | memory id not found (DELETE) | ignore / refresh list |
| `500` | upstream failure (LLM/embedding/DB down) | surface a generic error; the turn is atomic — nothing partial is returned |

A failed `/chat` does **not** persist a half-turn; it's safe to retry.

---

## 7. Code examples

### TypeScript (browser via your backend / Node)
```ts
// Types
export type ChatRequest = {
  user_id: string;
  message: string;
  session_id?: string | null;
};
export type ChatResult = {
  reply: string;
  session_id: string;
  recalled_memory_ids: string[];
  new_memory_ids: string[];
};

const BASE = "http://localhost:8000"; // your chat-memory host

export async function chat(req: ChatRequest): Promise<ChatResult> {
  const res = await fetch(`${BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error(`chat failed: ${res.status} ${await res.text()}`);
  return res.json();
}

// Usage in a conversation loop:
// const r = await chat({ user_id, message, session_id: conversationId });
// if (!conversationId) conversationId = r.session_id;
// render(r.reply);
```

### Python (if your backend is Python)
```python
import httpx

BASE = "http://localhost:8000"

async def chat(client: httpx.AsyncClient, user_id: str, message: str, session_id: str | None):
    r = await client.post(
        f"{BASE}/chat",
        json={"user_id": user_id, "message": message, "session_id": session_id},
        timeout=30.0,
    )
    r.raise_for_status()
    return r.json()  # {reply, session_id, recalled_memory_ids, new_memory_ids}
```

### curl
```bash
# Chat (new conversation)
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"user_id":"u_123","message":"remember I prefer terse answers"}'

# Chat (continue a conversation)
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"user_id":"u_123","session_id":"conv_abc","message":"how should you reply to me?"}'

# List memories
curl 'http://localhost:8000/memories?user_id=u_123'

# Forget one
curl -X DELETE http://localhost:8000/memories/<id>
```

---

## 8. Operational notes (for the integrator's awareness)

- **External dependencies:** the service needs its LLM (vLLM, OpenAI-compatible), embedding
  server, and Postgres+pgvector reachable. If any is down, `/chat` returns `500`. `/health` only
  checks the HTTP process, not the upstreams.
- **Episodic expiry:** episodic memories carry `expires_at` and are archived by a periodic cleanup
  job (`scripts/expire.py`, run via cron/systemd by ops). Expired items stop being recalled.
- **Tunables (server-side, not per-request):** extraction thresholds, recall score weights &
  threshold, episodic TTL, short-term window size — all configured by ops via env. Defaults are
  sane; if recall feels too noisy/strict, ask the chat-memory maintainer to tune them.
- **Versioning:** v0.1. Field additions are possible; breaking changes to documented endpoints
  will be called out.
