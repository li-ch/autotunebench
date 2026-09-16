"""Iteration log: one JSONL record per iteration with the FULL §9 field set.
Fields are never dropped casually (AGENTS.md rule)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

REQUIRED = {
    "ts",
    "iteration_id",
    "task_id",
    "candidate_id",
    "parent_id",
    "state_transitions",
    "model_route",
    "cost",
    "metrics",
    "asi_summary",
    "gates",
    "semantic_delta",
}
GATE_KEYS = {"G1", "G2", "G3", "G4", "G5"}


def build_record(**kw) -> dict:
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        "state_transitions": ["proposed"],
        "model_route": {"l2_calls": 0, "l4_calls": 0, "l5_calls": 0},
        "cost": {"api_usd": 0.0, "gpu_seconds": 0.0},
        "metrics": {"p50_ms": None, "speedup_vs_baseline": None, "cross_seed_std": None},
        "asi_summary": {"bottleneck_class": None, "hints_used": 0},
        "gates": {k: "n/a" for k in sorted(GATE_KEYS)},
        "semantic_delta": "",
        **kw,
    }
    validate(rec)
    return rec


def validate(rec: dict) -> None:
    missing = REQUIRED - set(rec)
    if missing:
        raise ValueError(f"iteration record missing fields: {sorted(missing)}")
    if set(rec["gates"]) != GATE_KEYS:
        raise ValueError("gates object must carry exactly G1..G5")
    if rec["state_transitions"][0] != "proposed":
        raise ValueError("state_transitions must start at proposed")


def append(log_path: str | Path, rec: dict) -> None:
    validate(rec)
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def read(log_path: str | Path) -> list[dict]:
    p = Path(log_path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line]
