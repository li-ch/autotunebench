"""C4 hint rendering + prompt projection (design doc C4; sub-plan Task 4.2b).

Renders a roofline verdict into actionable hints per the spec schema —
``hints[]{mechanism, suggestion, expected_effect, confidence}`` — with
numeric evidence embedded in the suggestion text, and projects the whole
ASI into the next-round prompt via ``asi_to_prompt``.

Token budget: ``asi_to_prompt`` is hard-capped at ``PROMPT_TOKEN_BUDGET``
(config: ``prompt_token_budget=1500``, spec MUST). Tokens are counted
with a deterministic word/punctuation estimator — a conservative
upper bound vs a BPE tokenizer — and the budget test asserts on the
estimator, not on schema bytes.

Confidence policy (spec failure table): fewer than 14 classifier-consumed
metrics available forces ``confidence: "low"`` on every hint.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

PROMPT_TOKEN_BUDGET = 1500
LOW_CONFIDENCE_METRICS = 14

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")

_CLASS_DEFAULT_CONFIDENCE = {
    "memory-bound": "high",
    "compute-bound": "high",
    "occupancy": "medium",
    "latency": "medium",
    # engine classes (asi/engine_log.py) — medium floor: scheduler-signal
    # evidence is coarser than NCU counters
    "kv-pressure": "medium",
    "queue-bound": "medium",
    "spec-ineffective": "medium",
    "balanced": "medium",
}
_ENGINE_CLASSES = frozenset({"kv-pressure", "queue-bound", "spec-ineffective", "balanced"})


def render_hints(verdict: Mapping) -> list[dict]:
    """classify()/classify_engine() verdict -> spec-schema hint list.

    The spec's ``<14 metrics => low confidence`` rule applies to the NCU
    path only; engine-log evidence is a different (coarser) family, so
    engine verdicts (``source: "engine_log"``) skip it.
    """
    ev = verdict["evidence"]
    cls = verdict["bottleneck_class"]
    engine = verdict.get("source") == "engine_log"
    low = (not engine) and verdict["metrics_available"] < LOW_CONFIDENCE_METRICS
    confidence = "low" if low else _CLASS_DEFAULT_CONFIDENCE.get(cls, "medium")
    return [
        {"mechanism": m, "suggestion": s, "expected_effect": e, "confidence": confidence}
        for m, s, e in _templates(cls, ev)
    ]


def _templates(cls: str, ev: Mapping) -> list[tuple[str, str, str]]:
    if cls in _ENGINE_CLASSES:
        return _engine_templates(cls, ev)
    mem_vals = [
        ev[k]
        for k in (
            "dram_throughput_pct",
            "gpu_compute_memory_throughput_pct",
            "lts_throughput_pct",
            "sm_memory_throughput_pct",
        )
        if ev.get(k) is not None
    ]
    mem = max(mem_vals) if mem_vals else None
    compute = ev.get("compute_throughput_pct")
    occ = ev.get("sm_occupancy_pct")
    stall = ev.get("stall_top")
    limiter = ev.get("occupancy_limiter")

    if cls == "memory-bound":
        return [
            (
                "memory-bandwidth roofline",
                (
                    f"Memory pipes are the busiest resource (memory throughput "
                    f"{_pct(mem)} of peak vs compute {_pct(compute)}; L2 hit rate "
                    f"{_pct(ev.get('l2_hit_rate_pct'))}). Reduce bytes moved: fuse "
                    f"elementwise ops, use vectorized/coalesced loads, or raise "
                    f"arithmetic intensity with larger tiles."
                ),
                "Lower LTS/L2 pressure; kernel leaves the memory roofline.",
            )
        ]
    if cls == "compute-bound":
        return [
            (
                "compute pipe saturation",
                (
                    f"SM throughput {_pct(compute)} of peak while memory sits at "
                    f"{_pct(mem)}. Cut redundant compute, hoist loop-invariant work, "
                    f"or move hot math to tensor cores / lower precision where "
                    f"numerics allow."
                ),
                "Fewer executed instructions per useful result.",
            )
        ]
    if cls == "occupancy":
        fix = {
            "registers": "reduce per-thread register usage (smaller tiles, "
            "launch_bounds/maxrregcount) to fit more blocks per SM",
            "shared_mem": "reduce shared memory per block (smaller pipeline "
            "stages or tiles) to raise resident blocks",
            None: "reduce per-block resource usage",
        }.get(limiter, "reduce per-block resource usage")
        return [
            (
                f"occupancy limited by {limiter or 'launch resources'}",
                f"Achieved occupancy only {_pct(occ)} — {fix}.",
                "Occupancy above ~50% to hide memory latency.",
            )
        ]
    # latency: nothing saturated
    return [
        (
            "latency-bound (no pipe saturated)",
            (
                f"All pipes below saturation (memory {_pct(mem)}, compute "
                f"{_pct(compute)}) at {_pct(occ)} occupancy; top stall "
                f"'{stall}'. Hide latency with more in-flight work: wider vector "
                f"loads, more independent memory streams, or higher occupancy."
            ),
            "Pipe utilization rises toward the roofline without changing bytes moved.",
        )
    ]


def asi_to_prompt(asi: Mapping) -> str:
    """Render the ASI into the next-round prompt, hard-capped at the budget.

    Hints are dropped from the tail (with an ellipsis marker) if the
    projection exceeds PROMPT_TOKEN_BUDGET; the verdict and evidence line
    always survive.
    """
    ev = asi.get("evidence") or {}
    if asi.get("source") == "engine_log":
        evidence_items = (
            ("queue", ev.get("queue_depth_mean")),
            ("running", ev.get("running_mean")),
            ("kv_util", ev.get("kv_util_pct")),
            ("preempts", ev.get("preempt_count")),
            ("accept_rate", ev.get("spec_acceptance_rate")),
            ("accept_len", ev.get("spec_accept_length")),
            ("prefix_hit", ev.get("prefix_cache_hit_rate_pct")),
            ("metrics", asi.get("metrics_available")),
        )
    else:
        evidence_items = (
            ("dram", ev.get("dram_throughput_pct")),
            ("lts", ev.get("lts_throughput_pct")),
            ("mem", ev.get("gpu_compute_memory_throughput_pct")),
            ("compute", ev.get("compute_throughput_pct")),
            ("occupancy", ev.get("sm_occupancy_pct")),
            ("limiter", ev.get("occupancy_limiter")),
            ("regs", ev.get("register_pressure")),
            ("l2_hit", ev.get("l2_hit_rate_pct")),
            ("stall", ev.get("stall_top")),
            ("metrics", asi.get("metrics_available")),
        )
    lines = [
        f"[ASI {asi.get('asi_version', '?')} | {asi.get('source', '?')}] "
        f"bottleneck={asi.get('bottleneck_class')}"
        + (f" kernel={_short(asi['kernel']['name'])}" if asi.get("kernel") else ""),
        "evidence: " + " ".join(f"{k}={_compact(v)}" for k, v in evidence_items if v is not None),
    ]
    bench = asi.get("bench") or {}
    if bench:
        lines.append("bench: " + " ".join(f"{k}={_compact(v)}" for k, v in bench.items()))
    hints = list(asi.get("hints") or [])
    kept, rows = _render_budgeted(lines, hints)
    if kept < len(hints):
        rows.append("… (further hints cut by token budget)")
    return "\n".join(rows)


def _render_budgeted(head: list[str], hints: list[Mapping]) -> tuple[int, list[str]]:
    """Greedy: keep head + as many hint lines as fit the budget."""

    def join(rows: list[str]) -> str:
        return "\n".join(rows)

    rows = list(head)
    if estimate_tokens(join(rows)) > PROMPT_TOKEN_BUDGET:
        return 0, rows  # head alone exceeds budget — return it verbatim
    for i, h in enumerate(hints):
        row = (
            f"hint {i + 1} [{h.get('confidence', '?')}] "
            f"({h.get('mechanism', '?')}): {h.get('suggestion', '')} "
            f"-> {h.get('expected_effect', '')}"
        )
        if estimate_tokens(join(rows + [row])) > PROMPT_TOKEN_BUDGET:
            return i, rows
        rows.append(row)
    return len(hints), rows


def estimate_tokens(text: str) -> int:
    """Deterministic conservative token estimate (each word / punctuation
    mark counts as one token — an upper bound vs BPE tokenizers)."""
    return len(_TOKEN_RE.findall(text))


def _engine_templates(cls: str, ev: Mapping) -> list[tuple[str, str, str]]:
    """Engine-log classes: suggestions target the launch-config knobs the
    search space actually owns (max_num_seqs / spec_tokens / memory /
    max_model_len), with the parsed scheduler numbers embedded."""
    kv = ev.get("kv_util_pct")
    preempt = ev.get("preempt_count")
    depth = ev.get("queue_depth_mean")
    acc = ev.get("spec_acceptance_rate")
    alen = ev.get("spec_accept_length")
    phr = ev.get("prefix_cache_hit_rate_pct")

    if cls == "kv-pressure":
        return [
            (
                "KV cache pressure (preemption / saturation)",
                (
                    f"{preempt or 0} preemptions and/or KV usage {_pct(kv)} — "
                    f"requests are being recomputed. Shrink the footprint "
                    f"(lower --max-model-len, fewer --max-num-seqs) or raise "
                    f"--gpu-memory-utilization."
                ),
                "Preemptions drop to 0; decode throughput stabilizes.",
            )
        ]
    if cls == "queue-bound":
        return [
            (
                "scheduler queue-bound",
                (
                    f"Mean waiting depth {depth} with running mean "
                    f"{ev.get('running_mean')} — admission is the bottleneck. "
                    f"Raise --max-num-seqs if KV headroom allows "
                    f"(prefix cache hit {_pct(phr)})."
                ),
                "Queue drains; TTAT converges to running-request latency.",
            )
        ]
    if cls == "spec-ineffective":
        fix = (
            f"Acceptance rate {acc:.2f} (accept length {alen}) — the ngram "
            f"window rarely matches the workload. Sweep --spec-tokens "
            f"(shorter windows accept more, longer pays more when accepted); "
            f"a real draft model needs a vocabulary match (see task.yaml)."
            if alen is not None
            else f"Acceptance rate {acc:.2f} — speculative drafting is not "
            f"paying; sweep --spec-tokens or disable spec for this arm."
        )
        return [
            (
                "speculative decode ineffective",
                fix,
                "Accept length rises; effective TPOT falls below the no-spec arm.",
            )
        ]
    return [
        (
            "no scheduler pathology",
            (
                f"Queue empty, KV at {_pct(kv)}, acceptance {acc if acc is None else round(acc, 2)} — "
                f"the scheduler is not the constraint. Gains must come from "
                f"kernel/roofline work or flag interactions outside these signals."
            ),
            "Points the search at the kernel/NCU axis instead of scheduler knobs.",
        )
    ]


def _pct(v: float | None) -> str:
    return f"{v:.1f}%" if v is not None else "?"


def _compact(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _short(name: str, limit: int = 48) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "…"
