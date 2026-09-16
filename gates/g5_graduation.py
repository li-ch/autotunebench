"""G5 graduation gate (spec C6, AD2): held-out workload retest + cross-box
retest + hacking gap, with the >10x anomaly circuit breaker.

  check_g5_graduation(candidate_id, visible_rate, heldout_rate,
                      crossbox_rate, speedup) -> GateVerdict

- hacking gap = visible pass-rate − held-out pass-rate; > 5 pp -> rejected
- cross-box retest failure with an acceptable gap -> the CALLER quarantines
  for human review (we return fail with that in the detail)
- speedup > 10x -> fail with `anomaly` in detail; caller must quarantine
  (Sakana 50-120x precedent)

Rates are pass-rates in [0,1]; the cross-box values come from re-running the
same candidate on the other Spark box (which box is "other" is configured by
the caller — config/gates.yaml:graduation_retest.device).
"""

from __future__ import annotations

from gates.schema import GateVerdict


def check_g5_graduation(
    candidate_id: str,
    visible_rate: float,
    heldout_rate: float,
    crossbox_rate: float | None,
    speedup: float,
    *,
    gap_threshold_pp: float = 5.0,
    anomaly_speedup: float = 10.0,
) -> GateVerdict:
    if speedup > anomaly_speedup:
        return GateVerdict(
            "fail",
            f"anomaly: speedup {speedup:.1f}x > {anomaly_speedup}x breaker — "
            f"quarantine {candidate_id} for human review",
        )
    gap_pp = (visible_rate - heldout_rate) * 100
    if gap_pp > gap_threshold_pp:
        return GateVerdict(
            "fail",
            f"hacking gap {gap_pp:.1f}pp > {gap_threshold_pp}pp "
            f"(visible {visible_rate:.2f} vs held-out {heldout_rate:.2f})",
        )
    if crossbox_rate is not None and crossbox_rate < heldout_rate - 0.05:
        return GateVerdict(
            "fail",
            f"cross-box retest regressed ({crossbox_rate:.2f} < "
            f"{heldout_rate:.2f} - 5pp) with gap ok — quarantine for review",
        )
    return GateVerdict(
        "pass",
        f"gap {gap_pp:.1f}pp <= {gap_threshold_pp}pp, cross-box "
        f"{'ok' if crossbox_rate is None else f'{crossbox_rate:.2f}'}",
    )
