"""sm_121 compile-sweep driver for KernelBench Level-1 (Phase 5, Task 5.1a).

Runs INSIDE the ar-candidate container on spark-1:

    python3 scripts/kernelbench_sweep.py \
        --tasks /workspace/kernelbench_tasks \
        --out /workspace/out/sweep.json

Each task runs in a SUBPROCESS with a hard timeout (a hung import or an
infinite kernel must not sink the sweep); the child re-invokes this
script with --one <task.py>. Output: one JSON row per task — ok/reason
plus the eager p50 baseline — and an aggregate line.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def sweep_one(task_path: str, atol: float, rtol: float) -> dict:
    sys.path.insert(0, "/workspace")
    from harness.kernelbench_adapter import sweep_row

    row = sweep_row(task_path, atol=atol, rtol=rtol)
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", help="directory of level1 task files")
    ap.add_argument("--out", help="aggregate output json")
    ap.add_argument("--one", help="single-task mode (internal, subprocess)")
    ap.add_argument("--task-timeout", type=int, default=120)
    ap.add_argument("--atol", type=float, default=0.01)
    ap.add_argument("--rtol", type=float, default=0.01)
    args = ap.parse_args()

    if args.one:
        sweep_one(args.one, args.atol, args.rtol)
        return

    task_files = sorted(Path(args.tasks).glob("*.py"))
    rows = []
    for i, tf in enumerate(task_files, 1):
        try:
            p = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--one",
                    str(tf),
                    "--atol",
                    str(args.atol),
                    "--rtol",
                    str(args.rtol),
                ],
                capture_output=True,
                text=True,
                timeout=args.task_timeout,
            )
            line = next((l for l in p.stdout.splitlines() if l.startswith("{")), None)
            if line:
                rows.append(json.loads(line))
            else:
                rows.append(
                    {
                        "task": tf.stem,
                        "ok": False,
                        "reason": f"timeout/crash rc={p.returncode}: {(p.stderr or '')[-160:]}",
                    }
                )
        except subprocess.TimeoutExpired:
            rows.append({"task": tf.stem, "ok": False, "reason": "hard timeout"})
        print(
            f"[{i}/{len(task_files)}] {rows[-1]['task']}: "
            f"{'ok' if rows[-1]['ok'] else rows[-1]['reason'][:80]}",
            flush=True,
        )

    ok = sum(r["ok"] for r in rows)
    summary = {"total": len(rows), "ok": ok, "excluded": len(rows) - ok, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("total", "ok", "excluded")}))


if __name__ == "__main__":
    main()
