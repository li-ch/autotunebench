#!/usr/bin/env python3
"""Generate the pilot workloads: visible (repo, seen by the loop) and
held-out (staged to the boxes' ~/eval only — agents must not see it).

    python3 scripts/gen_pilot_workloads.py
"""

from __future__ import annotations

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
            f.write(__import__("json").dumps(r) + "\n")
    print(f"{path}: {len(rows)} prompts")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    write(root / "experiments/spec_decode_pilot/workload/visible.jsonl", prompt_set(101, 24))
    write(
        root / "experiments/spec_decode_pilot/workload/_heldout_DO_NOT_COMMIT.jsonl",
        prompt_set(777, 24),
    )


if __name__ == "__main__":
    main()
