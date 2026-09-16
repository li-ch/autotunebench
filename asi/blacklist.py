"""Mechanism blacklist (spec C4 failure table; sub-plan Task 4.2c).

A hint mechanism that was adopted >=3 times without working is excluded
from subsequent prompts. Storage is the variants DB itself: recorded ASI
JSON hints carry ``adopted``/``worked`` flags, :func:`pdb.store.hint_failures`
aggregates them (the ``pdb.cli hint-failures`` surface already exists),
and this module marks outcomes and filters future prompt hints.

Expected first observation on the pilot DB: empty (zero ASI history) —
acceptance is that the query runs and returns cleanly, not that failures
exist yet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def mark_outcomes(asi: Mapping, *, adopted: bool, worked: bool) -> dict:
    """Copy asi with adopted/worked flags stamped on every hint.

    The loop records iteration N's ASI once its successor's outcome is
    known: adopted = the hints entered iteration N+1's prompt; worked =
    the successor improved. ``pdb.store.hint_failures`` counts
    adopted-and-not-worked per mechanism.
    """
    hints = [dict(h, adopted=adopted, worked=worked) for h in asi.get("hints", [])]
    return {**asi, "hints": hints}


def load_blacklist(conn, min_fails: int = 3) -> list[str]:
    """Mechanisms with >=min_fails adopted-then-failed occurrences."""
    from pdb import store

    return [row["mechanism"] for row in store.hint_failures(conn, min_fails)]


def exclude_mechanisms(hints: Iterable[Mapping], blacklist: Iterable[str]) -> list[dict]:
    """Drop blacklisted mechanisms before prompt rendering."""
    blocked = set(blacklist)
    return [dict(h) for h in hints if h.get("mechanism") not in blocked]
