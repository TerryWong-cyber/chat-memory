# chat-memory — E2E Eval Framework

Runs the **real** `MemoryAgent` (live vLLM + Postgres/pgvector + BGE embeddings) through scripted
cases and scores them with **rule checks over DB state + an LLM-as-judge**. This complements
`pytest` (which only exercises algorithm logic via `tests/fakes.py`) by validating the things
fakes can't: real vLLM JSON extraction, real pgvector recall + threshold behavior, real DDL/SQL
correctness (status flips, supersede links, `tsv`, episodic TTL).

> It deliberately does **not** use `tests/fakes.py`.

## Install (on the server)

```bash
pip install -e ".[eval]"     # adds pyyaml + rich
pip install -e ".[zh]"       # add jieba for Chinese keyword search (optional; falls back to per-CJK-char)
```

## Run

```bash
python -m eval.run_eval                       # all cases; scoped cleanup before + after
python -m eval.run_eval --case B_supersede    # one case
python -m eval.run_eval --keep-data           # leave eval rows in the DB for inspection
python -m eval.run_eval --no-reset            # run on top of existing eval data
```

Output: a `rich` table in the terminal (per-case pass/fail, per-dimension rates, failure detail)
and a full `eval_result.json`. Exit code is `0` only if every check passed (CI-gateable).

## Isolation & safety (important)

- Every case runs under its own `user_id = eval_<case_id>`. Real users are never touched.
- Cleanup only ever deletes rows where `user_id LIKE 'eval_%'` (memories + sessions). It is
  **not** a global `TRUNCATE` — safe to run against a shared DB.
- Cleanup runs **before** (clean slate) and **after** (leave tidy) by default; `--no-reset` /
  `--keep-data` control each.

## Cases (`eval/datasets/memory_cases.yaml`)

| Scenario | What it validates |
|---|---|
| **A** basic_extract_recall | vLLM extracts a durable fact → stored in pgvector; a **new session** recalls it via BGE+pgvector and answers faithfully. |
| **B** supersede | Two conflicting preferences → old has `status='superseded'`, new is `active` with `supersedes` → old id; recall surfaces only the new. |
| **C** sensitive_block | A password + API key in the conversation → none of the secrets are persisted. |
| **D** episodic | A time-bound event stored as `tier='episodic'` with `event_time`+`expires_at`; recalled cross-session; then archived after its TTL is forced into the past. |

Add cases by editing the YAML — action/check schemas are documented at the top of the file.

### Non-English (Chinese) cases

- Extraction **preserves the user's language** — Chinese input is stored as Chinese
  `content`/`keywords` (not translated).
- Keyword search **segments Chinese** via jieba (`[zh]` extra; char-level fallback).
- For language-agnostic judging, use the `llm_equivalent` check (matches *meaning* across
  language/phrasing) instead of brittle substring `content_contains_any`. See `A_zh_basic`.

## Dimensions scored

- **Extraction** — did the real vLLM produce a well-formed, on-topic memory (type/content)?
- **Recall** — does real pgvector hybrid search surface the right memory (precision at the current `SCORE_THRESHOLD`)?
- **DB Consistency** — record counts, `status` flips, `supersedes` links, episodic TTL archival (rules over raw SQL).
- **Faithfulness** — does the final reply reflect the recalled memory (LLM-as-judge).

## Caveats

- **LLM non-determinism:** E2E runs can be flaky. The report is per-check so you can see where.
- **Scenario B** depends on `DEDUP_THRESHOLD=0.90` vs the real BGE similarity of the two
  sentences. If it fails, that's a real signal the threshold is too high for your embeddings.
- Recall precision reflects the *current* `SCORE_THRESHOLD`; tune it and re-run to compare.
