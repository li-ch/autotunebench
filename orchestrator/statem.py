"""Iteration state machine (spec §4.2 lifecycle + C6 statuses)."""

from __future__ import annotations

from itertools import pairwise

PIPELINE = ["proposed", "sandboxed", "compiled", "validated", "benchmarked", "profiled", "scored"]
TERMINAL = ["committed", "rejected", "quarantined"]

ALLOWED = {
    **{s: {t} for s, t in pairwise(PIPELINE)},
    "scored": {"committed", "rejected", "quarantined"},
    # human adjudication can only downgrade, never resurrect silently
    "quarantined": {"committed", "rejected"},
    "committed": set(),
    "rejected": set(),
}


def next_state(current: str) -> str:
    allowed = ALLOWED.get(current)
    if allowed is None:
        raise ValueError(f"unknown state {current!r}")
    if len(allowed) != 1:
        raise ValueError(f"state {current!r} branches: choose one of {sorted(allowed)}")
    return next(iter(allowed))


def can_transition(current: str, target: str) -> bool:
    return target in ALLOWED.get(current, set())


def advance(states: list[str]) -> list[str]:
    """Validate a full state_transitions sequence from `proposed`."""
    if not states or states[0] != "proposed":
        raise ValueError("every iteration starts at `proposed`")
    for a, b in pairwise(states):
        if not can_transition(a, b):
            raise ValueError(f"illegal transition {a} -> {b}")
    return states
