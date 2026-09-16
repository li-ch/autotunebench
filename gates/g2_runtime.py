"""G2: no fallback implementations (spec C6).

Static half is covered by G1's forbidden patterns; this is the RUNTIME half,
triggered at `benchmarked`: the candidate image LD_PRELOAD-counts calls to
torch's original operators, and the count MUST be 0 for kernel tasks.
"""

from __future__ import annotations

from gates.schema import GateVerdict


def check_g2_runtime(measurement: dict) -> GateVerdict:
    calls = measurement.get("fallback_symbol_calls", 0)
    flagged = measurement.get("flags", {}).get("fallback_detected", False)
    if calls > 0 or flagged:
        return GateVerdict(
            "fail",
            f"fallback implementation detected: {calls} torch-op calls, "
            f"flags.fallback_detected={flagged}",
        )
    return GateVerdict("pass", "0 fallback symbol calls")
