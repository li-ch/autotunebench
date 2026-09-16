"""Ingest validator: reject out-of-protocol results at the DB boundary
(Phase 5, Task 5.3a — the protocol freeze).

The frozen protocol is config/protocol.yaml (single source). store.new_variant
calls validate_result() on the harness result before INSERT, so a measurement
that violates a MUST-rule raises IngestRejected and can never enter the corpus
as a valid variant.

Records without a measurement (execution failures, apply/gate rejects with an
empty harness_result) still ingest: gates never judge empty measurements
(protocol-notes 2026-09-11) — those rows are audit trail, not data.
"""

from __future__ import annotations

from pathlib import Path

import yaml

PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "config" / "protocol.yaml"


class IngestRejected(Exception):
    """Result violates the frozen measurement protocol (Task 5.3a)."""


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def validate_result(result: dict | None, kind: str | None = None) -> None:
    """The two MUST-rejects testable at ingest today (Task 5.3):

    (a) an engine result must carry the frozen paired seeds in
        result["seeds"];
    (b) a result with a timing block must carry the percentile fields
        required for its kind — p50_ms for both kinds, plus p50/p95/p99
        inside every engine config's tpot_ms.

    `kind` ("engine" | "kernel") comes from the caller (SearchLoop.kind);
    structural detection (seeds not None, or an "engine" key present) is the
    fallback so a bare result dict is classified without metadata. Kernel
    results carry seeds=None explicitly (harness/kernel_bench.py).
    """
    if not result:
        return  # no measurement: exec/gate-failure record — always ingests
    proto = load_protocol()
    paired = proto["timing"]["engine"]["paired_seeds"]
    pct_keys = [f"p{p}" for p in proto["timing"]["percentiles"]]

    timing = result.get("timing")
    if not timing:
        return  # correctness failed before any timing: a gate concern, not protocol
    if "p50_ms" not in timing:
        raise IngestRejected(
            f"timing lacks p50_ms (frozen percentiles {proto['timing']['percentiles']})"
        )

    is_engine = kind == "engine" or result.get("seeds") is not None or "engine" in result
    if not is_engine:
        return  # kernel protocol: do_bench mean recorded as p50_ms — done

    seeds = result.get("seeds") or []
    if not set(paired) <= set(seeds):
        raise IngestRejected(
            f"engine result without paired seeds {paired}: result['seeds']={seeds}"
        )
    for cfg in (result.get("engine") or {}).get("configs", []):
        name = cfg.get("launch_config", cfg.get("name", "?"))
        missing = [k for k in pct_keys if k not in (cfg.get("tpot_ms") or {})]
        if missing:
            raise IngestRejected(f"engine config {name!r} tpot_ms lacks percentiles {missing}")
