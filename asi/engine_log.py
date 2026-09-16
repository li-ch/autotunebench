"""C4 engine-log ASI source (design doc C4 engine counterpart; Task 4.2c).

Parses vLLM v0.29 scheduler output — the structured engine-signal surface
(queue depth / KV occupancy / preemptions / spec-decode acceptance) rather
than raw traces; this path is the research-contribution surface per the
design doc. Line formats are captured from the pinned ar-engine:vllm image
on dgx-spark-2, 2026-09-14, spec-decode ON (ngram/4)
— observability/engine-log-capture-2026-09-14*.txt:

  [loggers.py:310] Engine 000: ... Running: 3 reqs, Waiting: 0 reqs,
      GPU KV cache usage: 0.0%, Prefix cache hit rate: 82.4%
  [metrics.py:120] SpecDecoding metrics: Mean acceptance length: 5.00, ...
      Avg Draft acceptance rate: 100.0%

Honesty notes from that capture (protocol-notes 2026-09-14):
- The M1 acceptance_rate ENDPOINT probe returned null on this known
  spec-decode-on run — the log path above is the working source.
- No preemption events occurred even at tiny KV (usage peaked 1.8%); the
  preempt pattern matches vLLM's "is preempted" event form and is
  validated synthetically in tests, counting 0 on the real captures.
- Waiting stayed 0 in both captures; the nonzero-queue branch is likewise
  synthetic-validated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

_STAT = re.compile(
    r"Running: (?P<running>\d+) reqs, Waiting: (?P<waiting>\d+) reqs, "
    r"GPU KV cache usage: (?P<kv>[0-9.]+)%"
)
_PREFIX_HIT = re.compile(r"Prefix cache hit rate: (?P<phr>[0-9.]+)%")
_SPEC = re.compile(
    r"Mean acceptance length: (?P<alen>[0-9.]+).*?"
    r"Avg Draft acceptance rate: (?P<arate>[0-9.]+)%"
)
_PREEMPT = re.compile(r"is preempted|preempted by", re.IGNORECASE)

SIGNAL_FIELDS = (
    "queue_depth_mean",
    "running_mean",
    "kv_util_pct",
    "preempt_count",
    "spec_acceptance_rate",
    "spec_accept_length",
    "prefix_cache_hit_rate_pct",
)

KV_PRESSURE_PCT = 90.0
LOW_ACCEPTANCE = 0.5


def parse_engine_log(text: str) -> dict:
    """vLLM v0.29 scheduler log -> engine_signals (spec C4 schema + extras).

    Means are over the ~10 s stat-line samples; acceptance takes the last
    SpecDecoding line (cumulative window); preempt_count is the whole-log
    event count. Absent families stay ``None`` — never invented.
    """
    running: list[float] = []
    waiting: list[float] = []
    kv: list[float] = []
    phr: list[float] = []
    accept_len: float | None = None
    accept_rate: float | None = None
    preempt_count = 0
    for line in text.splitlines():
        m = _STAT.search(line)
        if m:
            running.append(int(m["running"]))
            waiting.append(int(m["waiting"]))
            kv.append(float(m["kv"]))
            p = _PREFIX_HIT.search(line)
            if p:
                phr.append(float(p["phr"]))
        s = _SPEC.search(line)
        if s:
            accept_len = float(s["alen"])
            accept_rate = float(s["arate"]) / 100.0
        if _PREEMPT.search(line):
            preempt_count += 1

    signals = {
        "queue_depth_mean": _mean(waiting),
        "running_mean": _mean(running),
        "kv_util_pct": _mean(kv),
        "preempt_count": preempt_count,
        "spec_acceptance_rate": accept_rate,
        "spec_accept_length": accept_len,
    }
    if phr:
        signals["prefix_cache_hit_rate_pct"] = phr[-1]
    return signals


def classify_engine(signals: Mapping) -> dict:
    """Engine-side verdict: same shape as asi.roofline.classify().

    Classes (engine vocabulary, distinct from the kernel roofline set):
    kv-pressure | queue-bound | spec-ineffective | balanced.
    """
    kv = signals.get("kv_util_pct")
    preempt = signals.get("preempt_count") or 0
    depth = signals.get("queue_depth_mean")
    acc = signals.get("spec_acceptance_rate")

    if preempt > 0 or (kv is not None and kv >= KV_PRESSURE_PCT):
        cls = "kv-pressure"
    elif depth is not None and depth >= 1.0:
        cls = "queue-bound"
    elif acc is not None and acc < LOW_ACCEPTANCE:
        cls = "spec-ineffective"
    else:
        cls = "balanced"

    available = [k for k in SIGNAL_FIELDS if signals.get(k) is not None]
    return {
        "bottleneck_class": cls,
        "evidence": dict(signals),
        "metrics_available": len(available),
        "missing_metrics": sorted(k for k in SIGNAL_FIELDS if signals.get(k) is None),
    }


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None
