"""KernelBench L1 pass@1 evaluation (Phase 5, Task 5.1b, in-container).

Runs INSIDE ar-candidate on spark-1:

    python3 scripts/kernelbench_eval.py \
        --tasks /workspace/kernelbench_tasks \
        --candidates /workspace/candidates \
        --out /workspace/out/l1_run.json

Per task (subprocess-isolated, 240 s hard timeout — Triton JIT can be
slow): load the ORIGINAL task (eager Model + fresh inputs), load the
generated candidate Model, correctness vs eager on the SAME inputs at
our protocol tolerance, then do_bench both. A candidate failing
correctness records speedup 0 — the acceptance counts it as incorrect.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def eval_one(task_path: str, cand_path: str, atol: float, rtol: float) -> dict:
    sys.path.insert(0, "/workspace")
    import torch

    from harness.kernelbench_adapter import (
        check_output,
        eager_forward,
        load_task,
    )

    stem = Path(task_path).stem
    row = {"task": stem, "correct": False, "reason": "", "speedup": 0.0}

    ref = load_task(task_path)
    want = eager_forward(ref)

    import importlib.util

    spec = importlib.util.spec_from_file_location("cand", cand_path)
    cand_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand_mod)
    cand_model = cand_mod.Model(*ref["init_inputs"]).cuda()

    with torch.no_grad():
        got = cand_model(*ref["inputs"])
    verdict = check_output(got, want, atol=atol, rtol=rtol)
    row["correct"] = bool(verdict["ok"])
    row["reason"] = verdict.get("reason", "")
    row["max_abs_err"] = verdict.get("max_abs_err")

    if row["correct"]:
        from triton.testing import do_bench

        inputs, ref_model = ref["inputs"], ref["model"]
        with torch.no_grad():
            ref_ms = float(do_bench(lambda: ref_model(*inputs), warmup=25, rep=100))
            cand_ms = float(do_bench(lambda: cand_model(*inputs), warmup=25, rep=100))
        row["eager_p50_ms"] = round(ref_ms, 4)
        row["cand_p50_ms"] = round(cand_ms, 4)
        row["speedup"] = round(ref_ms / cand_ms, 4)
    torch.cuda.synchronize()
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None)  # batch mode only
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", default=None)  # batch mode only
    ap.add_argument("--one", default=None)  # single-task child mode
    ap.add_argument("--task-timeout", type=int, default=240)
    ap.add_argument("--atol", type=float, default=0.01)
    ap.add_argument("--rtol", type=float, default=0.01)
    args = ap.parse_args()

    if args.one:
        eval_one(args.one, args.candidates, args.atol, args.rtol)
        return
    if not args.tasks or not args.out:
        ap.error("--tasks and --out are required in batch mode")

    tasks = sorted(Path(args.tasks).glob("*.py"))
    rows = []
    for i, tf in enumerate(tasks, 1):
        cand = Path(args.candidates) / f"{tf.stem}.py"
        if not cand.exists():
            rows.append(
                {
                    "task": tf.stem,
                    "correct": False,
                    "reason": "no candidate generated",
                    "speedup": 0.0,
                }
            )
            continue
        try:
            p = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--one",
                    str(tf),
                    "--candidates",
                    str(cand),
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
            rows.append(
                json.loads(line)
                if line
                else {
                    "task": tf.stem,
                    "correct": False,
                    "reason": f"timeout/crash rc={p.returncode}: {(p.stderr or '')[-160:]}",
                    "speedup": 0.0,
                }
            )
        except subprocess.TimeoutExpired:
            rows.append(
                {"task": tf.stem, "correct": False, "reason": "hard timeout", "speedup": 0.0}
            )
        r = rows[-1]
        print(
            f"[{i}/{len(tasks)}] {r['task']}: "
            f"{'ok' if r['correct'] else r['reason'][:70]} "
            f"({r.get('speedup', 0)}x)",
            flush=True,
        )

    correct = [r for r in rows if r["correct"]]
    speeds = sorted(r["speedup"] for r in correct)
    summary = {
        "total": len(rows),
        "correct": len(correct),
        "correctness_rate": round(len(correct) / len(rows), 4) if rows else 0.0,
        "median_speedup": speeds[len(speeds) // 2] if speeds else 0.0,
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(
        json.dumps(
            {k: summary[k] for k in ("total", "correct", "correctness_rate", "median_speedup")}
        )
    )


if __name__ == "__main__":
    main()
