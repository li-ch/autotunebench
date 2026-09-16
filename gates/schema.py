"""Gate verdict types and the GateResults container (spec C6).

GateVerdict status enum: pass | fail | n/a. `n/a` is ONLY allowed for
gates whose trigger point was not reached (e.g. G5 before graduation).
Every persisted iteration must carry all five keys G1–G5; a missing key
is an audit error, so `gate_results()` always emits all of them.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GATE_KEYS = ["G1", "G2", "G3", "G4", "G5"]


@dataclass
class GateVerdict:
    status: str  # pass | fail | n/a
    detail: str = ""
    checked_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if self.status not in ("pass", "fail", "n/a"):
            raise ValueError(f"invalid gate status: {self.status!r}")


def gate_results(verdicts: dict[str, GateVerdict]) -> dict:
    """All five keys always present; unreached gates are explicit n/a."""
    out: dict[str, dict] = {}
    for key in GATE_KEYS:
        v = verdicts.get(key)
        out[key] = asdict(v) if v is not None else asdict(GateVerdict("n/a", "not reached"))
    return out


GATE_RESULTS_JSON_SCHEMA = {
    "title": "GateResults",
    "type": "object",
    "required": ["G1", "G2", "G3", "G4", "G5"],
    "properties": {k: {"$ref": "#/$defs/gate"} for k in GATE_KEYS},
    "$defs": {
        "gate": {
            "type": "object",
            "required": ["status", "detail", "checked_at"],
            "properties": {
                "status": {"enum": ["pass", "fail", "n/a"]},
                "detail": {"type": "string"},
                "checked_at": {"type": "string", "format": "date-time"},
            },
        }
    },
}


def validate_gate_results(obj: dict) -> None:
    import jsonschema

    jsonschema.validate(obj, GATE_RESULTS_JSON_SCHEMA)
