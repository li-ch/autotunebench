"""C5 router ledger: append-only JSONL budget accounting.

Every LLM call appends one record; budget counters aggregate from the ledger
(the ledger is the single source, never in-memory state).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(
        self,
        *,
        candidate_id: str,
        task_type: str,
        tier: int,
        model: str,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        task_id: str = "unknown",
    ) -> None:
        rec = {
            "ts": datetime.now(UTC).isoformat(),
            "candidate_id": candidate_id,
            "task_id": task_id,
            "task_type": task_type,
            "tier": tier,
            "model": model,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": round(cost_usd, 6),
        }
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line]

    def totals(self) -> dict:
        by_task: dict[str, float] = {}
        by_iteration: dict[str, float] = {}
        queries_by_task: dict[str, int] = {}
        calls_by_tier = {2: 0, 4: 0, 5: 0}
        total = 0.0
        for r in self.records():
            total += r["cost_usd"]
            by_iteration[r["candidate_id"]] = (
                by_iteration.get(r["candidate_id"], 0.0) + r["cost_usd"]
            )
            by_task[r["task_id"]] = by_task.get(r["task_id"], 0.0) + r["cost_usd"]
            queries_by_task[r["task_id"]] = queries_by_task.get(r["task_id"], 0) + 1
            calls_by_tier[r["tier"]] = calls_by_tier.get(r["tier"], 0) + 1
        return {
            "total_usd": total,
            "by_iteration": by_iteration,
            "by_task": by_task,
            "queries_by_task": queries_by_task,
            "calls_by_tier": calls_by_tier,
        }

    def exceeds(self, budgets: dict, *, task_id: str, candidate_id: str) -> str | None:
        """Name of the first HARD budget exceeded, else None.

        ``per_task_llm_queries`` is a bare integer limit (spec C5 table 5-1
        hard cap); the USD budgets are {warn, hard_stop} dicts.
        """
        t = self.totals()
        q_limit = budgets.get("per_task_llm_queries")
        if isinstance(q_limit, dict):
            q_limit = q_limit.get("hard_stop")
        checks = (
            ("per_task_llm_queries", t["queries_by_task"].get(task_id, 0), q_limit),
            (
                "per_iteration_usd",
                t["by_iteration"].get(candidate_id, 0.0),
                budgets.get("per_iteration_usd", {}).get("hard_stop"),
            ),
            (
                "per_task_usd",
                t["by_task"].get(task_id, 0.0),
                budgets.get("per_task_usd", {}).get("hard_stop"),
            ),
            (
                "per_session_usd",
                t["total_usd"],
                budgets.get("per_session_usd", {}).get("hard_stop"),
            ),
        )
        for name, spent, limit in checks:
            if limit is not None and spent >= limit:
                return name
        return None
