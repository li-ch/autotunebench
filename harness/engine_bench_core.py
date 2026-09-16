"""C3 engine harness protocol core: flush-cache enforcement, paired-seed
measurement, percentile + cross-seed statistics (spec C3 engine half).

Unit-tested on the Mac against a stub server; the CLI (below) runs inside
the candidate container on an execution node and drives a real engine over
loopback inside the network-less namespace.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable

WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "omicron",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
]


class ProtocolViolation(Exception):
    """Measurement attempted outside the protocol (e.g. without flush)."""


class FlushTracker:
    """A measurement for a (config, seed) pair requires a preceding flush."""

    def __init__(self) -> None:
        self._flushed: set[tuple[str, int]] = set()

    def mark(self, config: str, seed: int) -> None:
        self._flushed.add((config, seed))

    def require(self, config: str, seed: int) -> None:
        if (config, seed) not in self._flushed:
            raise ProtocolViolation(
                f"warm-cache injection: measuring config={config!r} seed={seed} "
                f"without a preceding flush_cache"
            )


def gen_workload(seed: int, requests: int, prompt_tokens: int) -> list[str]:
    """Deterministic per-seed prompt set (paired-seed protocol)."""
    rng = random.Random(seed)
    out = []
    for _ in range(requests):
        n = max(1, prompt_tokens // len(WORDS))
        out.append(" ".join(rng.choice(WORDS) for _ in range(n * len(WORDS))))
    return out


def percentiles(xs: list[float], ps: tuple[int, ...] = (50, 95, 99)) -> dict[str, float]:
    if not xs:
        raise ProtocolViolation("no measurements to summarize")
    xs = sorted(xs)
    out = {}
    for p in ps:
        k = min(len(xs) - 1, max(0, round((p / 100) * (len(xs) - 1))))
        out[f"p{p}"] = xs[k]
    return out


def cross_seed_std(seed_means: list[float]) -> float:
    """Relative stdev across paired seeds — first-class fairness metric."""
    if len(seed_means) < 2:
        return 0.0
    return statistics.stdev(seed_means) / statistics.mean(seed_means)


def bench_config(
    config_name: str,
    seeds: list[int],
    measure: Callable[[int], dict],
    tracker: FlushTracker,
    prepare: Callable[[int], None] | None = None,
) -> dict:
    """Run one launch config across all paired seeds. `prepare(seed)` runs
    immediately before each seed's measurement (flush_cache + mark);
    `measure(seed)` returns {'ttft_s': [...], 'total_s': [...],
    'tokens_out': int} for that seed."""
    ttft_all: list[float] = []
    total_all: list[float] = []
    seed_means: list[float] = []
    tokens = 0
    for seed in seeds:
        if prepare is not None:
            prepare(seed)
        tracker.require(config_name, seed)
        r = measure(seed)
        ttft_all += r["ttft_s"]
        total_all += r["total_s"]
        seed_means.append(statistics.mean(r["total_s"]))
        tokens += r["tokens_out"]
    wall = sum(total_all)
    return {
        "launch_config": config_name,
        "ttft_ms": {k: v * 1000 for k, v in percentiles(ttft_all).items()},
        "tpot_ms": {k: v * 1000 for k, v in percentiles(total_all).items()},
        "throughput_tok_s": tokens / wall if wall else 0.0,
        "acceptance_rate": None,  # filled from /metrics when spec-decode is on
        "cross_seed_std": cross_seed_std(seed_means),
    }
