"""E2E eval entrypoint. Runs scripted cases against the REAL MemoryAgent and prints a report.

Examples::

    python -m eval.run_eval                      # run all cases, scoped cleanup before+after
    python -m eval.run_eval --case B_supersede   # run one case
    python -m eval.run_eval --keep-data          # leave eval rows in the DB for inspection
    python -m eval.run_eval --no-reset           # don't wipe eval_* rows first (run on top)

Exit code: 0 if every check passed, 1 otherwise (usable as a CI gate — but expect LLM flakiness).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from chat_memory.agent import MemoryAgent
from chat_memory.config import settings

from eval.db_probe import EVAL_USER_PREFIX, cleanup_eval_data, fetch_user_memories, set_expires_past_for
from eval.evaluators import CheckResult, Evaluator

DEFAULT_DATASET = str(Path(__file__).resolve().parent / "datasets" / "memory_cases.yaml")


@dataclass
class CaseResult:
    case_id: str
    scenario: str
    description: str
    checks: list[CheckResult] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.error is None and bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def pass_count(self) -> int:
        return sum(1 for c in self.checks if c.passed)


# ── action execution ──────────────────────────────────────────────────────────


async def do_action(agent: MemoryAgent, user_id: str, action: dict[str, Any], ctx: dict[str, Any]) -> None:
    kind = action["type"]
    if kind == "chat":
        sess = action.get("session")
        session_id = f"{user_id}__{sess}" if sess else None
        res = await agent.chat(user_id=user_id, user_message=action["message"], session_id=session_id)
        ctx[f"chat:{sess or 'last'}"] = res
        ctx["chat:last"] = res
    elif kind == "recall":
        recalled = await agent.recall(action["query"], user_id)
        ctx[f"recall:{action['store_as']}"] = recalled
    elif kind == "db_set_expires_past":
        await set_expires_past_for(user_id, action["content_contains"])
    elif kind == "expire_due":
        await agent.expire_due()
    else:
        raise ValueError(f"unknown action type: {kind}")


async def run_case(agent: MemoryAgent, evaluator: Evaluator, case: dict[str, Any]) -> CaseResult:
    user_id = f"{EVAL_USER_PREFIX}{case['id']}".lower()
    ctx: dict[str, Any] = {"user_id": user_id}
    result = CaseResult(case_id=case["id"], scenario=case.get("scenario", ""), description=case.get("description", ""))
    try:
        for action in case.get("actions", []):
            await do_action(agent, user_id, action, ctx)
        ctx["_memories"] = await fetch_user_memories(user_id)
        for check in case.get("checks", []):
            result.checks.append(await evaluator.run_check(check, ctx))
    except Exception as exc:  # a crashed case is recorded, not fatal
        result.error = f"{type(exc).__name__}: {exc}"
    return result


# ── reporting ─────────────────────────────────────────────────────────────────


def _safe(s: str, n: int = 70) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _mask_url(url: str) -> str:
    """Hide the password in a URL like postgresql://user:pass@host."""
    if "://" in (url or "") and "@" in url:
        scheme, rest = url.split("://", 1)
        if "@" in rest:
            creds, host = rest.split("@", 1)
            if ":" in creds:
                user = creds.split(":", 1)[0]
                return f"{scheme}://{user}:***@{host}"
    return url


def _dimension_stats(results: list[CaseResult]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for r in results:
        for c in r.checks:
            d = stats.setdefault(c.dimension, {"pass": 0, "total": 0})
            d["total"] += 1
            if c.passed:
                d["pass"] += 1
    return stats


def print_report(results: list[CaseResult]) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        rich = True
    except Exception:  # pragma: no cover - rich is in the `eval` extra
        rich = False

    total = sum(len(r.checks) for r in results)
    passed = sum(r.pass_count for r in results)
    rate = (100.0 * passed / total) if total else 0.0

    if rich:
        t = Table(title="chat-memory E2E eval — cases", show_lines=False)
        t.add_column("Case", style="bold")
        t.add_column("Scenario")
        t.add_column("Checks", justify="right")
        t.add_column("Status")
        for r in results:
            status = "[red]ERROR[/red]" if r.error else ("[green]PASS[/green]" if r.passed else "[red]FAIL[/red]")
            t.add_row(r.case_id, r.scenario, f"{r.pass_count}/{len(r.checks)}", status)
        console.print(t)

        fails = [c for r in results for c in r.checks if not c.passed]
        if fails or any(r.error for r in results):
            f = Table(title="Failures / errors", show_lines=False)
            f.add_column("Case")
            f.add_column("Dimension")
            f.add_column("Check")
            f.add_column("Detail")
            for r in results:
                if r.error:
                    f.add_row(r.case_id, "-", "-", _safe(r.error))
            for c in fails:
                f.add_row("", c.dimension, c.name, _safe(c.detail))
            console.print(f)

        dims = _dimension_stats(results)
        d = Table(title="By dimension", show_lines=False)
        d.add_column("Dimension")
        d.add_column("Pass", justify="right")
        d.add_column("Rate", justify="right")
        for name, s in sorted(dims.items()):
            dr = 100.0 * s["pass"] / s["total"] if s["total"] else 0.0
            d.add_row(name, f"{s['pass']}/{s['total']}", f"{dr:.0f}%")
        console.print(d)
        console.print(f"[bold]Overall: {passed}/{total} checks passed ({rate:.0f}%)[/bold]")
    else:
        print("== cases ==")
        for r in results:
            status = "ERROR" if r.error else ("PASS" if r.passed else "FAIL")
            print(f"  [{status}] {r.case_id} ({r.scenario}) {r.pass_count}/{len(r.checks)}")
            if r.error:
                print(f"        error: {r.error}")
            for c in r.checks:
                if not c.passed:
                    print(f"        FAIL {c.dimension}/{c.name}: {_safe(c.detail)}")
        print(f"== Overall: {passed}/{total} ({rate:.0f}%) ==")


def write_json(results: list[CaseResult], out_path: str) -> None:
    total = sum(len(r.checks) for r in results)
    passed = sum(r.pass_count for r in results)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "database_url": _mask_url(settings.database_url),
            "llm_base_url": settings.llm_base_url,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "score_threshold": settings.score_threshold,
            "dedup_threshold": settings.dedup_threshold,
            "episodic_default_ttl_days": settings.episodic_default_ttl_days,
        },
        "summary": {
            "total_checks": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": (100.0 * passed / total) if total else 0.0,
            "by_dimension": _dimension_stats(results),
        },
        "cases": [
            {
                "id": r.case_id,
                "scenario": r.scenario,
                "description": r.description,
                "passed": r.passed,
                "error": r.error,
                "checks": [c.as_dict() for c in r.checks],
            }
            for r in results
        ],
    }
    Path(out_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    print(f"\n详细结果已写入: {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def load_cases(path: str, only: Optional[str]) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    cases = data.get("cases", [])
    if only:
        cases = [c for c in cases if c["id"] == only]
        if not cases:
            raise SystemExit(f"no case with id {only!r} in {path}")
    return cases


async def amain(args: argparse.Namespace) -> int:
    print(
        "E2E eval → REAL services:\n"
        f"  DB      = {settings.database_url}\n"
        f"  LLM     = {settings.llm_base_url}  (model={settings.llm_model})\n"
        f"  EMBED   = {settings.embedding_model} (dim={settings.embedding_dim})"
    )

    agent = MemoryAgent()
    evaluator = Evaluator(agent.llm)

    if not args.no_reset:
        n = await cleanup_eval_data()
        print(f"pre-run cleanup: removed {n} eval rows")

    cases = load_cases(args.dataset, args.case)
    results: list[CaseResult] = []
    for case in cases:
        print(f"  running {case['id']} ({case.get('scenario', '')}) ...")
        results.append(await run_case(agent, evaluator, case))

    if not args.keep_data:
        n = await cleanup_eval_data()
        print(f"post-run cleanup: removed {n} eval rows (use --keep-data to inspect)")

    print()
    print_report(results)
    write_json(results, args.out)

    return 0 if all(r.passed for r in results) else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="chat-memory E2E eval (real services).")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="path to cases YAML")
    p.add_argument("--out", default="eval_result.json", help="output JSON report path")
    p.add_argument("--case", default=None, help="run only one case by id")
    p.add_argument("--no-reset", action="store_true", help="don't wipe eval_* rows before running")
    p.add_argument("--keep-data", action="store_true", help="don't wipe eval_* rows after running")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    sys.exit(asyncio.run(amain(args)))


if __name__ == "__main__":
    main()
