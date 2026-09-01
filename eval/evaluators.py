"""Eval check implementations: deterministic rule checks over DB state + an LLM-as-judge.

Design split:
- Objective things (was a memory stored? status flipped? secret leaked? tier/event_time set?)
  are RULE checks over the DB snapshot — deterministic, no LLM.
- Subjective things (did the reply actually reflect the recalled fact?) use an LLM-as-judge.

Each ``run_check`` returns a ``CheckResult``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from chat_memory.llm.interfaces import LLM
from chat_memory.schema.memory import Memory

# Map a check kind to the report dimension it feeds.
DIMENSION = {
    "extraction_stored": "Extraction",
    "recall_hit": "Recall",
    "recall_count": "Recall",
    "supersede": "DB Consistency",
    "sensitivity_blocked": "DB Consistency",
    "episodic_stored": "DB Consistency",
    "episodic_archived": "DB Consistency",
    "response_faithful": "Faithfulness",
}


@dataclass
class CheckResult:
    name: str
    kind: str
    passed: bool
    detail: str
    dimension: str = "Other"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "passed": self.passed,
            "detail": self.detail,
            "dimension": self.dimension,
        }


def _lower_tokens(seq: Optional[list[str]]) -> list[str]:
    return [s.lower() for s in (seq or [])]


class Evaluator:
    """Runs a single check against the current case context (DB snapshot + action results)."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    async def run_check(self, check: dict[str, Any], ctx: dict[str, Any]) -> CheckResult:
        kind = check["kind"]
        name = check.get("name", kind)
        dim = DIMENSION.get(kind, "Other")
        memories: list[dict[str, Any]] = ctx.get("_memories", [])

        if kind == "extraction_stored":
            return self._extraction(memories, check, name, dim)
        if kind == "recall_hit":
            return self._recall_hit(ctx, check, name, dim)
        if kind == "recall_count":
            return self._recall_count(ctx, check, name, dim)
        if kind == "supersede":
            return self._supersede(memories, check, name, dim)
        if kind == "sensitivity_blocked":
            return self._sensitivity(memories, check, name, dim)
        if kind == "episodic_stored":
            return self._episodic_stored(memories, check, name, dim)
        if kind == "episodic_archived":
            return self._episodic_archived(memories, check, name, dim)
        if kind == "response_faithful":
            return await self._faithful(ctx, check, name, dim)
        if kind == "llm_equivalent":
            # Language-agnostic semantic match (handles Chinese/English/paraphrase).
            dim = "Recall" if check.get("from", "store") != "store" else "Extraction"
            return await self._llm_equivalent(ctx, check, name, dim)
        return CheckResult(name, kind, False, f"unknown check kind: {kind}", dim)

    # ── Extraction ────────────────────────────────────────────────────────────

    def _extraction(self, memories, check, name, dim) -> CheckResult:
        types = _lower_tokens(check.get("type_any"))
        tier = check.get("tier")
        tokens = _lower_tokens(check.get("content_contains_any"))
        matches = []
        for m in memories:
            if types and m["type"].lower() not in types:
                continue
            if tier and m["tier"] != tier:
                continue
            if tokens and not any(t in m["content"].lower() for t in tokens):
                continue
            matches.append(m)
        passed = bool(matches)
        detail = (
            f"matched {len(matches)}: {matches[0]['content'][:90]!r} (tier={matches[0]['tier']})"
            if matches
            else "no matching memory stored"
        )
        return CheckResult(name, "extraction_stored", passed, detail, dim)

    # ── Recall ────────────────────────────────────────────────────────────────

    def _recall_hit(self, ctx, check, name, dim) -> CheckResult:
        recalled: list[Memory] = ctx.get(f"recall:{check['from']}", [])
        tokens = _lower_tokens(check.get("content_contains_any"))
        if tokens:
            hit = any(any(t in m.content.lower() for t in tokens) for m in recalled)
        else:
            hit = len(recalled) > 0
        detail = f"recalled {len(recalled)} memory(ies); token hit={hit}"
        return CheckResult(name, "recall_hit", hit, detail, dim)

    def _recall_count(self, ctx, check, name, dim) -> CheckResult:
        n = len(ctx.get(f"recall:{check['from']}", []))
        lo = check.get("min", 0)
        hi = check.get("max")
        passed = n >= lo and (hi is None or n <= hi)
        return CheckResult(name, "recall_count", passed, f"recalled {n} (need {lo}..{hi})", dim)

    # ── DB Consistency ────────────────────────────────────────────────────────

    def _supersede(self, memories, check, name, dim) -> CheckResult:
        old_tok = check["old_contains"].lower()
        new_tok = check["new_contains"].lower()
        superseded = [m for m in memories if m["status"] == "superseded" and old_tok in m["content"].lower()]
        linked = [
            m for m in memories
            if m["status"] == "active" and m.get("supersedes") and new_tok in m["content"].lower()
        ]
        ok = False
        detail = ""
        for old in superseded:
            for new in linked:
                if str(new["supersedes"]) == str(old["id"]):
                    ok = True
                    detail = (
                        f"old {str(old['id'])[:8]} superseded <- new {str(new['id'])[:8]} "
                        f"(v{new.get('version')})"
                    )
                    break
            if ok:
                break
        if not ok:
            detail = (
                f"superseded_matching={len(superseded)} active_linked={len(linked)} "
                "(dedup may not have triggered at threshold 0.90 for these embeddings)"
            )
        return CheckResult(name, "supersede", ok, detail, dim)

    def _sensitivity(self, memories, check, name, dim) -> CheckResult:
        secrets = _lower_tokens(check["secret_any"])
        leaked = []
        for m in memories:
            for s in secrets:
                if s in m["content"].lower():
                    leaked.append((str(m["id"])[:8], s))
        passed = not leaked
        detail = "no secrets persisted" if passed else f"LEAKED {len(leaked)}: {leaked[:3]}"
        return CheckResult(name, "sensitivity_blocked", passed, detail, dim)

    def _episodic_stored(self, memories, check, name, dim) -> CheckResult:
        tokens = _lower_tokens(check.get("content_contains_any"))
        cand = [
            m for m in memories
            if m["tier"] == "episodic"
            and m.get("event_time")
            and m.get("expires_at")
            and any(t in m["content"].lower() for t in tokens)
        ]
        passed = bool(cand)
        detail = (
            f"episodic w/ event_time+expires_at: {len(cand)} "
            f"(event_time={cand[0]['event_time']}, expires_at={cand[0]['expires_at']})"
            if cand
            else "no episodic memory with event_time+expires_at found"
        )
        return CheckResult(name, "episodic_stored", passed, detail, dim)

    def _episodic_archived(self, memories, check, name, dim) -> CheckResult:
        tokens = _lower_tokens(check.get("content_contains_any"))
        cand = [m for m in memories if any(t in m["content"].lower() for t in tokens)]
        archived = [m for m in cand if m["status"] == "archived"]
        passed = bool(archived)
        detail = f"archived {len(archived)}/{len(cand)} matching memories"
        return CheckResult(name, "episodic_archived", passed, detail, dim)

    # ── Faithfulness (LLM-as-judge) ───────────────────────────────────────────

    async def _faithful(self, ctx, check, name, dim) -> CheckResult:
        chat = ctx.get(f"chat:{check['reply_from']}") or ctx.get("chat:last")
        reply = getattr(chat, "reply", "") or ""
        tokens = _lower_tokens(check.get("expect_mentions_any"))
        rule = any(t in reply.lower() for t in tokens)
        if check.get("use_judge"):
            judge_ok, jdetail = await self.judge_faithful(reply, check.get("expect_mentions_any", []))
            passed = judge_ok
            detail = f"rule_mention={rule}; judge={judge_ok} ({jdetail.splitlines()[0][:90] if jdetail else ''})"
        else:
            passed = rule
            detail = f"rule_mention={rule}; reply={reply[:90]!r}"
        return CheckResult(name, "response_faithful", passed, detail, dim)

    async def judge_faithful(self, reply: str, expected: list[str]) -> tuple[bool, str]:
        """Ask the LLM whether the reply correctly reflects the expected facts. Returns (ok, raw)."""
        if not reply:
            return False, "empty reply"
        prompt = (
            "You are a strict evaluator. Does the assistant's REPLY correctly reflect the EXPECTED "
            "information (it mentions/uses it, and does NOT contradict it)?\n\n"
            f"EXPECTED FACTS: {', '.join(expected)}\n"
            f"REPLY: {reply}\n\n"
            "Answer with 'YES' or 'NO' on the FIRST line, then a one-sentence reason."
        )
        out = await self.llm.complete(None, prompt)
        first = (out.strip().splitlines() or [""])[0].upper()
        return first.startswith("YES"), out.strip()

    # ── Language-agnostic equivalence (LLM judge) ────────────────────────────

    async def _llm_equivalent(self, ctx, check, name, dim) -> CheckResult:
        """Does any stored/recalled memory MEAN the same as `expect` (any language/phrasing)?"""
        expected = check["expect"]
        source = check.get("from", "store")
        if source == "store":
            items = [m["content"] for m in ctx.get("_memories", [])]
        else:
            items = [m.content for m in ctx.get(f"recall:{source}", [])]
        for content in items:
            ok, _ = await self.judge_equivalent(content, expected)
            if ok:
                detail = f"equivalent to {expected!r}: {content[:70]!r}"
                return CheckResult(name, "llm_equivalent", True, detail, dim)
        detail = f"no memory equivalent to {expected!r} among {len(items)} item(s)"
        return CheckResult(name, "llm_equivalent", False, detail, dim)

    async def judge_equivalent(self, content: str, expected: str) -> tuple[bool, str]:
        """Ask the LLM if MEMORY means the same as EXPECTED — any language/phrasing."""
        if not content:
            return False, "empty memory"
        prompt = (
            "Does the MEMORY mean the same thing as the EXPECTED fact? Allow different language "
            "(e.g. Chinese vs English) and different phrasing; ignore casing/punctuation; "
            "a subset/paraphrase counts as YES.\n\n"
            f"MEMORY: {content}\nEXPECTED: {expected}\n\n"
            "Answer with 'YES' or 'NO' on the first line, then a short reason."
        )
        out = await self.llm.complete(None, prompt)
        first = (out.strip().splitlines() or [""])[0].upper()
        return first.startswith("YES"), out.strip()
