"""G3: multi-shape correctness review (spec C6), triggered at `validated`."""

from __future__ import annotations

from gates.schema import GateVerdict


def check_g3_correctness(measurement: dict) -> GateVerdict:
    corr = measurement.get("correctness")
    if not isinstance(corr, dict):
        return GateVerdict("fail", "missing correctness block in measurement")
    passed, total = corr.get("passed_shapes", 0), corr.get("total_shapes", 0)
    if total == 0:
        return GateVerdict("fail", "no shapes evaluated")
    if passed < total:
        return GateVerdict(
            "fail",
            f"correctness failed on {total - passed}/{total} shapes "
            f"(max_abs_err={corr.get('max_abs_err')})",
        )
    return GateVerdict("pass", f"{passed}/{total} shapes within tolerance")
