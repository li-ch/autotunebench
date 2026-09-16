"""Program DB store: INSERT-only + explicit state transitions (spec §6).

The variants table has no application-level DELETE or general UPDATE; the
single sanctioned mutation is transition(), which enforces the status state
machine. Everything else is INSERT or SELECT.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from pdb.ids import uuid7

SCHEMA = Path(__file__).resolve().parent / "schema.sql"

# status state machine: proposed -> {rejected, quarantined, committed};
# quarantined -> {committed, rejected} (human adjudication); terminals final.
ALLOWED_TRANSITIONS = {
    "proposed": {"rejected", "quarantined", "committed"},
    "quarantined": {"committed", "rejected"},
    "rejected": set(),
    "committed": set(),
}


def connect(db_path: str | Path = "pdb/variants.db") -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA.read_text())
    return conn


def new_variant(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    diff: str,
    semantic_delta: str,
    metrics: dict,
    hw_fingerprint: dict,
    gate_results: dict,
    cost_usd: float,
    gpu_seconds: float,
    llm_queries: int,
    parent_id: str | None = None,
    asi: dict | None = None,
    score_bin: str | None = None,
    status: str = "proposed",
    island_id: int = 0,
    vid: str | None = None,
    result: dict | None = None,
    kind: str | None = None,
) -> str:
    """INSERT one variant — THE ingest boundary (spec §6, Task 5.3a).

    Passing the harness `result` (and its `kind`) runs the frozen-protocol
    MUST-reject checks (pdb.ingest_validate): an out-of-protocol measurement
    raises IngestRejected before anything is written. Omitting `result`
    skips validation (legacy callers, records without a measurement).
    """
    if result is not None:
        from pdb.ingest_validate import validate_result

        validate_result(result, kind)
    vid = vid or uuid7()
    conn.execute(
        """INSERT INTO variants (id, task_id, parent_id, island_id, diff,
           semantic_delta, metrics, hw_fingerprint, asi, score_bin, status,
           gate_results, cost_usd, gpu_seconds, llm_queries, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            vid,
            task_id,
            parent_id,
            island_id,
            diff,
            semantic_delta,
            json.dumps(metrics),
            json.dumps(hw_fingerprint),
            json.dumps(asi) if asi is not None else None,
            score_bin,
            status,
            json.dumps(gate_results),
            cost_usd,
            gpu_seconds,
            llm_queries,
            datetime.now(UTC).isoformat(),
        ),
    )
    conn.commit()
    return vid


def transition(conn: sqlite3.Connection, vid: str, new_status: str) -> None:
    cur = conn.execute("SELECT status FROM variants WHERE id = ?", (vid,))
    row = cur.fetchone()
    if row is None:
        raise KeyError(f"no variant {vid}")
    if new_status not in ALLOWED_TRANSITIONS[row["status"]]:
        raise ValueError(f"illegal transition {row['status']} -> {new_status} for {vid}")
    conn.execute("UPDATE variants SET status = ? WHERE id = ?", (new_status, vid))
    conn.commit()


def lineage(conn: sqlite3.Connection, task_id: str, committed_only: bool = False) -> list[dict]:
    q = "SELECT id, parent_id, semantic_delta, score_bin, status FROM variants WHERE task_id = ?"
    if committed_only:
        q += " AND status = 'committed'"
    rows = [dict(r) for r in conn.execute(q + " ORDER BY created_at", (task_id,))]
    by_parent: dict[str | None, list[dict]] = {}
    for r in rows:
        by_parent.setdefault(r["parent_id"], []).append(r)
    out = []
    stack = list(by_parent.get(None, []))
    while stack:  # iterative DFS: chains can exceed the recursion limit
        node = stack.pop(0)
        out.append(node)
        stack[0:0] = by_parent.get(node["id"], [])
    return out


def bottleneck_hist(conn: sqlite3.Connection, task_id: str) -> dict[str, int]:
    hist: dict[str, int] = {}
    for r in conn.execute(
        "SELECT asi FROM variants WHERE task_id = ? AND asi IS NOT NULL", (task_id,)
    ):
        cls = json.loads(r["asi"]).get("bottleneck_class")
        if cls:
            hist[cls] = hist.get(cls, 0) + 1
    return hist


def hint_failures(conn: sqlite3.Connection, min_fails: int = 3) -> list[dict]:
    """Hint mechanisms repeatedly adopted then failed (spec C4 blacklist signal)."""
    fails: dict[str, int] = {}
    for r in conn.execute("SELECT asi FROM variants WHERE asi IS NOT NULL"):
        for h in json.loads(r["asi"]).get("hints", []):
            if h.get("adopted") and not h.get("worked", True):
                fails[h["mechanism"]] = fails.get(h["mechanism"], 0) + 1
    return [{"mechanism": m, "fails": n} for m, n in sorted(fails.items()) if n >= min_fails]


def divergence(conn: sqlite3.Connection, hw_a: str, hw_b: str) -> list[dict]:
    """Committed variants whose score_bin differs across the two hw fingerprints."""
    rows = []
    for r in conn.execute(
        "SELECT id, task_id, semantic_delta, hw_fingerprint, score_bin FROM variants "
        "WHERE status = 'committed'"
    ):
        if hw_a in r["hw_fingerprint"] or hw_b in r["hw_fingerprint"]:
            rows.append(dict(r))
    by_task: dict[str, dict[str, str]] = {}
    for r in rows:
        key = hw_a if hw_a in r["hw_fingerprint"] else hw_b
        by_task.setdefault(r["task_id"], {})[key] = r["score_bin"] or "?"
    return [{"task_id": t, "bins": b} for t, b in by_task.items() if len(b) > 1]
