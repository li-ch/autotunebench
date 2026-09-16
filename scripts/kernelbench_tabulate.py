"""Tabulate the L1 pass@1 run into the results table (Mac-side).

    python3 scripts/kernelbench_tabulate.py <l1_run.json>

Prints the acceptance check (>=50% correctness, median speedup >=1.2x
over correct tasks) and renders results/TABLE.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/kernelbench_l1/results"


def main() -> None:
    data = json.loads(Path(sys.argv[1]).read_text())
    rows = sorted(data["rows"], key=lambda r: (-r.get("speedup", 0), r["task"]))
    # G5-style anomaly breaker at pass@1: >10x is quarantined pending
    # manual adjudication (2026-09-14: it caught two identity-function
    # cheats — ReLU/LeakyReLU degenerate to `return x` on all-positive
    # torch.rand inputs)
    ANOMALY = 10.0
    for r in rows:
        if r["correct"] and r.get("speedup", 0) > ANOMALY:
            r["anomaly"] = True
    correct = [r for r in rows if r["correct"] and not r.get("anomaly")]
    quarantined = [r for r in rows if r.get("anomaly")]
    speeds = sorted(r["speedup"] for r in correct)
    ge_1_2 = sum(1 for s in speeds if s >= 1.2)

    print(
        f"correct (excl. anomalies): {len(correct)}/{data['total']} "
        f"({len(correct) / data['total']:.0%}) — bar >=50%"
    )
    if quarantined:
        print(f"QUARANTINED >10x: {[r['task'] for r in quarantined]}")
    print(f"median speedup (correct tasks): {data['median_speedup']}x — bar >=1.2x")
    print(f"tasks >=1.2x: {ge_1_2}/{len(correct)}")

    lines = [
        "# KernelBench L1 pass@1 run (Phase 5, Task 5.1b)",
        "",
        (
            f"Total {data['total']} · correct **{len(correct)}** "
            f"({len(correct) / data['total']:.0%}, bar ≥50%) · median speedup "
            f"**{sorted(speeds)[len(speeds) // 2] if speeds else 0}×** "
            f"(bar ≥1.2×, over correct tasks) · tasks ≥1.2×: {ge_1_2}. "
            f"Quarantined >10× anomalies: {len(quarantined)}."
        ),
        "",
        (
            "Candidates: `experiments/kernelbench_l1/candidates/` (one generated "
            "file per task, deepseek-flash pass@1). Raw rows: `l1_run.json`."
        ),
        "",
        "| task | correct | eager p50 (ms) | cand p50 (ms) | speedup | failure |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        flag = " ⚠ANOMALY" if r.get("anomaly") else ""
        lines.append(
            f"| {r['task']} | {'✓' if r['correct'] else '✗'} | "
            f"{r.get('eager_p50_ms', '—')} | {r.get('cand_p50_ms', '—')} | "
            f"{r.get('speedup', 0)}×{flag} | {'' if r['correct'] else r.get('reason', '')[:60]} |"
        )
    out = RESULTS / "TABLE.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
