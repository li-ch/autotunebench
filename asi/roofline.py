"""GB10 roofline bottleneck classifier (design doc C4; sub-plan Task 4.2a).

Memory-bound evidence on GB10 leads with LTS/L2 vocabulary (owner decision
D3b, 2026-09-14): the platform exposes no ``dram__*`` counters, so
``evidence.dram_throughput_pct`` stays ``None`` here and is populated only
when the counter exists (future held-out discrete-GPU hardware).

Classification order (first match wins):
  memory-bound -> compute-bound -> occupancy -> latency

Thresholds calibrated against the P3 probe's two real GB10 kernels
(state/idle_work/P3-ncu-probe.md): cutlass gemm (memory pipes 57.50% vs
compute 44.75% -> memory-bound), torch randn (nothing above 29%, occupancy
54%, long-scoreboard stalls -> latency). The spec's synthetic case (DRAM
90% / occupancy 20%) classifies memory-bound through the same rule.
"""

from __future__ import annotations

from collections.abc import Mapping

MEMORY_FAMILY = {
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "gpu_compute_memory_throughput_pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed": "lts_throughput_pct",
    "sm__memory_throughput.avg.pct_of_peak_sustained_elapsed": "sm_memory_throughput_pct",
}
COMPUTE_METRIC = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
OCCUPANCY_METRIC = "sm__warps_active.avg.pct_of_peak_sustained_active"
L2_HIT_METRIC = "lts__t_sector_hit_rate.pct"
REGS_PER_THREAD = "launch__registers_per_thread"
KERNEL_TIME = "gpu__time_duration.sum"
OCCUPANCY_LIMITS = {
    "launch__occupancy_limit_registers": "registers",
    "launch__occupancy_limit_blocks": "blocks",
    "launch__occupancy_limit_shared_mem": "shared_mem",
    "launch__occupancy_limit_warps": "warps",
}
STALL_PREFIX = "smsp__pcsamp_warps_issue_stalled_"
STALL_EXCLUDE_SUFFIX = "_not_issued"

MEMORY_BOUND_PCT = 50.0
COMPUTE_BOUND_PCT = 60.0
OCCUPANCY_LOW_PCT = 30.0
REGS_HIGH = 128
REGS_MEDIUM = 64

CONSUMED = (
    set(MEMORY_FAMILY)
    | {COMPUTE_METRIC, OCCUPANCY_METRIC, L2_HIT_METRIC, REGS_PER_THREAD}
    | set(OCCUPANCY_LIMITS)
)


def classify(metrics: Mapping[str, float | None]) -> dict:
    """Classify one kernel's metric dict -> roofline verdict.

    Returns ``{bottleneck_class, evidence, metrics_available, missing_metrics}``.
    ``metrics_available`` counts the classifier-consumed metrics that carried
    values — the spec's ``<14 => low hint confidence`` rule (4.2b) reads it.
    """
    mem = {name: metrics[name] for name in MEMORY_FAMILY if metrics.get(name) is not None}
    compute = metrics.get(COMPUTE_METRIC)
    occupancy = metrics.get(OCCUPANCY_METRIC)
    mem_max = max(mem.values(), default=None)

    if (
        mem_max is not None
        and mem_max >= MEMORY_BOUND_PCT
        and (compute is None or mem_max > compute)
    ):
        bottleneck = "memory-bound"
    elif compute is not None and compute >= COMPUTE_BOUND_PCT:
        bottleneck = "compute-bound"
    elif occupancy is not None and occupancy < OCCUPANCY_LOW_PCT:
        bottleneck = "occupancy"
    else:
        bottleneck = "latency"

    evidence = {field: metrics.get(name) for name, field in MEMORY_FAMILY.items()}
    evidence["compute_throughput_pct"] = compute
    evidence["sm_occupancy_pct"] = occupancy
    evidence["l2_hit_rate_pct"] = metrics.get(L2_HIT_METRIC)
    evidence["register_pressure"] = _register_pressure(metrics.get(REGS_PER_THREAD))
    evidence["occupancy_limiter"] = _occupancy_limiter(metrics)
    evidence["stall_top"] = _stall_top(metrics)

    available = {name for name in CONSUMED if metrics.get(name) is not None}
    available |= {
        name for name in metrics if name.startswith(STALL_PREFIX) and metrics[name] is not None
    }
    return {
        "bottleneck_class": bottleneck,
        "evidence": evidence,
        "metrics_available": len(available),
        "missing_metrics": sorted(name for name in CONSUMED if name not in available),
    }


def _register_pressure(regs: float | None) -> str | None:
    if regs is None:
        return None
    if regs >= REGS_HIGH:
        return "high"
    if regs >= REGS_MEDIUM:
        return "medium"
    return "low"


def _occupancy_limiter(metrics: Mapping[str, float | None]) -> str | None:
    limits = {
        label: metrics[name]
        for name, label in OCCUPANCY_LIMITS.items()
        if metrics.get(name) is not None
    }
    if not limits:
        return None
    return min(limits, key=limits.get)


def _stall_top(metrics: Mapping[str, float | None]) -> str | None:
    best_name, best_val = None, None
    for name, value in metrics.items():
        if not name.startswith(STALL_PREFIX) or name.endswith(STALL_EXCLUDE_SUFFIX):
            continue
        if value is None:
            continue
        if best_val is None or value > best_val:
            best_name, best_val = name, value
    return best_name[len(STALL_PREFIX) :] if best_name else None
