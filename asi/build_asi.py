"""C4 ASI pipeline — NCU path (design doc C4; sub-plan Task 4.2a/4.2b).

``build_asi(ncu_csv, bench_result)`` translates an NCU ``--csv --page raw``
export into an ASIJson dict: parse -> roofline classification
(:mod:`asi.roofline`) -> numeric evidence -> actionable hints
(:func:`asi.hints.render_hints`). Raw ncu/nsys dumps are never handed to
the LLM (spec MUST) — only this classified summary is.

Scope: the engine-log path is Task 4.2c and lands in a later session;
``engine_signals`` ships as ``None`` until then.

CSV shape (P3 probe, ncu 2025.3.1 on GB10): optional non-CSV preamble
(``==PROF==`` lines), a quoted header row — 11 metadata columns (``ID``
.. ``CC``) then one column per metric — a units row with an empty kernel
name, then one row per profiled kernel. Metric columns are detected by
lowercase names with digits/underscores/dots, so metadata-column drift
across NCU versions does not shift parsing.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping

from asi.engine_log import classify_engine, parse_engine_log
from asi.hints import render_hints
from asi.roofline import KERNEL_TIME, classify

_NON_NUMERIC = {"", "nan", "no data"}
# metric columns start at the first header cell that is all lowercase with
# digits/underscores/dots (e.g. "gpu__time_duration.sum"); every metadata
# header before it ("ID" .. "CC") contains uppercase or a space
_METRIC_NAME = re.compile(r"[a-z][a-z0-9_.]*")
_BENCH_ECHO_FIELDS = ("p50_ms", "speedup_vs_baseline", "cross_seed_std")


def parse_ncu_csv(text: str) -> list[dict]:
    """Parse NCU raw-page CSV text -> ``[{name, metrics}]`` per kernel.

    Preamble lines outside the quoted CSV, the units row (empty kernel
    name), and non-numeric cells are dropped; non-numeric cells become
    ``None`` rather than errors (string-typed attributes are legit NCU
    columns — P3 lists six).
    """
    lines = [line for line in text.splitlines() if line.lstrip().startswith('"')]
    if not lines:
        raise ValueError("no CSV header row found in ncu output")
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    header = rows[0]
    first = _first_metric_column(header)
    try:
        name_col = header.index("Kernel Name")
    except ValueError as exc:
        raise ValueError(f"header lacks 'Kernel Name': {header[:first]}") from exc
    metric_names = header[first:]

    records = []
    for row in rows[1:]:
        if len(row) <= max(first, name_col):
            continue
        kernel_name = row[name_col].strip()
        if not kernel_name:  # units row / blank
            continue
        padded = row[first:] + [""] * (len(metric_names) - len(row[first:]))
        records.append(
            {
                "name": kernel_name,
                "metrics": {name: _num(value) for name, value in zip(metric_names, padded)},
            }
        )
    return records


def build_asi(
    ncu_csv: str | None = None, engine_log: str | None = None, bench_result: Mapping | None = None
) -> dict:
    """Three-stage translation, spec C4 interface (NCU and engine-log paths).

    ``ncu_csv`` -> roofline classification of the dominant kernel;
    ``engine_log`` -> scheduler-signal classification (asi/engine_log.py,
    validated against the 2026-09-14 spec-decode-on capture). Callers that
    cannot profile degrade to no-ASI mode at the loop level (spec failure
    table) instead of calling this.
    """
    if ncu_csv is None:
        if engine_log is None:
            raise ValueError("build_asi requires ncu_csv or engine_log")
        signals = parse_engine_log(engine_log)
        verdict = classify_engine(signals)
        return {
            "asi_version": "1.0",
            "source": "engine_log",
            "kernel": None,
            "bottleneck_class": verdict["bottleneck_class"],
            "evidence": verdict["evidence"],
            "metrics_available": verdict["metrics_available"],
            "missing_metrics": verdict["missing_metrics"],
            "bench": _bench_echo(bench_result),
            "hints": render_hints({**verdict, "source": "engine_log"}),
            "engine_signals": signals,
        }
    records = parse_ncu_csv(ncu_csv)
    if not records:
        raise ValueError("no kernel records in ncu_csv — nothing was profiled")

    dominant = max(records, key=lambda r: r["metrics"].get(KERNEL_TIME) or 0.0)
    verdict = classify(dominant["metrics"])
    return {
        "asi_version": "1.0",
        "source": "ncu",
        "kernel": {
            "name": dominant["name"],
            "time_ns": dominant["metrics"].get(KERNEL_TIME),
        },
        "bottleneck_class": verdict["bottleneck_class"],
        "evidence": verdict["evidence"],
        "metrics_available": verdict["metrics_available"],
        "missing_metrics": verdict["missing_metrics"],
        "bench": _bench_echo(bench_result),
        "hints": render_hints(verdict),  # asi/hints.py (Task 4.2b)
        "engine_signals": None,  # Task 4.2c (session 4)
    }


def _first_metric_column(header: list[str]) -> int:
    for i, cell in enumerate(header):
        if _METRIC_NAME.fullmatch(cell):
            return i
    raise ValueError("no metric columns found (expected ncu --csv --page raw output)")


def _num(value: str | None) -> float | None:
    if value is None:
        return None
    s = value.strip().replace(",", "")
    if s.lower() in _NON_NUMERIC:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _bench_echo(bench_result: Mapping | None) -> dict | None:
    if not bench_result:
        return None
    echo = {k: bench_result[k] for k in _BENCH_ECHO_FIELDS if k in bench_result}
    return echo or None
