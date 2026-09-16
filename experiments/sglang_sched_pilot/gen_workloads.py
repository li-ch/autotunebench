#!/usr/bin/env python3
"""Generate the sglang_sched_pilot workloads (B2): visible (repo, seen by
the loop) and held-out (staged to the box's ~/eval only — agents must not
see it).

Mirrors scripts/gen_pilot_workloads.py (the vLLM pilot's generator)
function-for-function with the SAME seeds, so the sglang arm sees the
byte-identical visible prompt set — the workload is held fixed across the
engine-breadth comparison; only the engine varies.

    python3 experiments/sglang_sched_pilot/gen_workloads.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

TOPICS = (
    "cuda kernels",
    "memory hierarchies",
    "network protocols",
    "databases",
    "compilers",
    "operating systems",
    "machine learning",
    "distributed systems",
    "caching",
    "scheduling",
    "quantization",
    "inference serving",
)
ROLES = (
    "Explain",
    "Summarize the trade-offs of",
    "Compare",
    "Design",
    "Analyze the failure modes of",
    "Optimize",
)


def prompt_set(seed: int, n: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        role, topic = rng.choice(ROLES), rng.choice(TOPICS)
        depth = rng.choice(
            [
                "in two paragraphs",
                "as a numbered list of five points",
                "for a systems engineer",
                "with one concrete example",
            ]
        )
        out.append({"id": f"s{seed}-{i:03d}", "prompt": f"{role} {topic} {depth}."})
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{path}: {len(rows)} prompts")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    write(
        root / "experiments" / "sglang_sched_pilot" / "workload" / "visible.jsonl",
        prompt_set(101, 24),
    )
    write(
        root / "experiments" / "sglang_sched_pilot" / "workload" / "_heldout_DO_NOT_COMMIT.jsonl",
        prompt_set(777, 24),
    )


if __name__ == "__main__":
    main()
