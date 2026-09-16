"""G5 held-out retest driver, MLX path (Phase 6 Track C, C2a chunk 3).

Runs the heterogeneous held-out leg of G5 on the sanctioned device
(Mac + Apple MLX, owner decision D6-9-A; config/protocol.yaml devices
comment; protocol-notes 2026-09-16):

    uv run python -m orchestrator.heldout_mlx --task gelu_tune \
        --variant 01a09e4f-3c1d-72f5-9f0a-8eb23fe17733 --dry-run

Flow (mirrors scripts/graduate_kernel.py's GB10 shape, device-swapped):
 1. read the committed variant row from the program DB READ-ONLY — the
    diff/semantic_delta are the port's provenance (the port is the
    algorithm-level translation and the emitted record cites both);
 2. LocalExecutor run A (--impl baseline): re-derives the MAC-side
    baseline p50 (per-device re-derivation, D6-9-A; cross_box_rule by
    analogy — ratios only, absolute ms never compared across devices);
 3. LocalExecutor run B (--impl candidate): correctness over the task's
    task.yaml shapes on MLX + fair timing; the executor injects
    speedup_vs_baseline = MAC baseline p50 / candidate p50;
 4. emit the exact gates.g5_graduation.check_g5_graduation input record
    (gate_inputs() maps it 1:1 onto the gate's signature — the gate
    itself is NOT modified).

--dry-run (C2a's sanctioned mode): emit the record and STOP. No verdict
is computed, written, or recorded anywhere (no pdb mutation, no
gate_results write, no status transition) — running the retest for real
and recording its verdict is session C2b. The non-dry-run branch exists
so C2b has a wired path: it computes the GateVerdict into the record
under out/ (gitignored) but still writes nothing to the DB — recording
is a separate, owner-visible step.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path

from orchestrator.local_executor import LocalExecutor

PORTS_DIR = Path(__file__).resolve().parents[1] / "harness" / "mlx_ports"
DEVICE = "m5-max/mlx"  # the sanctioned held-out device (D6-9-A)


def load_variant(db_path: Path, vid: str) -> dict:
    """Read-only variant row (metrics JSON-decoded). The held-out path
    never mutates the program DB."""
    if not db_path.exists():
        raise SystemExit(f"program DB not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM variants WHERE id = ?", (vid,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise SystemExit(f"variant {vid} not found in {db_path}")
    v = dict(row)
    v["metrics"] = json.loads(v.get("metrics") or "{}")
    return v


def visible_rate_of(variant: dict) -> tuple[float, str]:
    """The visible-device pass-rate of the committed variant, with its
    derivation basis. The pilot schema stores no explicit per-shape rate;
    the kernel harness only emits a timing block when
    passed_shapes == total_shapes (harness/kernel_bench.py main), so a
    committed variant with recorded timing has visible rate 1.0."""
    if "p50_ms" not in (variant.get("metrics") or {}):
        raise SystemExit(
            f"variant {variant['id']} has no recorded timing — cannot derive "
            "a visible rate (only measured, committed variants are retestable)"
        )
    return 1.0, (
        "committed kernel variant with a recorded timing block — "
        "harness/kernel_bench.py only times when passed_shapes == "
        "total_shapes, so the visible-device pass-rate is full; the pilot "
        "schema stores no explicit per-shape rate"
    )


def assemble_record(
    variant: dict,
    port_path: Path,
    baseline_run: dict,
    candidate_run: dict,
    *,
    dry_run: bool,
) -> dict:
    base_hr = baseline_run.get("harness_result") or {}
    cand_hr = candidate_run.get("harness_result") or {}
    cor = cand_hr.get("correctness") or {}
    tim = cand_hr.get("timing") or None
    heldout_rate = (
        cor["passed_shapes"] / cor["total_shapes"] if cor.get("total_shapes") else 0.0
    )
    vis_rate, vis_basis = visible_rate_of(variant)
    record = {
        "candidate_id": variant["id"],
        "task": cand_hr.get("task_id") or variant["task_id"],
        "device": DEVICE,
        "dry_run": dry_run,
        # -- exactly what gates.g5_graduation.check_g5_graduation consumes:
        "visible_rate": vis_rate,
        "visible_rate_basis": vis_basis,
        "heldout_rate": heldout_rate,
        "crossbox_rate": None,  # no cross-box leg on the held-out-device path
        "speedup": (tim or {}).get("speedup_vs_baseline"),
        # ------------------------------------------------------------------
        "gate": {
            "status": "not-evaluated",
            "detail": "dry-run: C2a wires the path; C2b runs the retest "
            "and records the verdict",
        },
        "audit": {
            "variant": {
                "id": variant["id"],
                "status": variant["status"],
                "score_bin": variant["score_bin"],
                "semantic_delta": variant["semantic_delta"],
                "metrics": variant["metrics"],
            },
            "port": str(port_path),
            "port_basis": "algorithm-level port (D6-9-A): no Triton on "
            "Metal — the committed artifact is NOT what runs",
            "baseline_run": {
                "impl": "baseline",
                "p50_ms": (base_hr.get("timing") or {}).get("p50_ms"),
                "correctness": base_hr.get("correctness"),
                "exit_code": baseline_run.get("exit_code"),
                "wall_s": baseline_run.get("wall_s"),
            },
            "candidate_run": {
                "impl": "candidate",
                "timing": tim,
                "correctness": cor,
                "exit_code": candidate_run.get("exit_code"),
                "wall_s": candidate_run.get("wall_s"),
            },
            "preflight": candidate_run.get("preflight"),
        },
    }
    if tim is None:
        record["gate"]["detail"] = (
            "no candidate timing (correctness or exec failure) — not evaluable"
        )
    return record


def gate_inputs(record: dict) -> dict:
    """1:1 mapping onto gates.g5_graduation.check_g5_graduation's signature
    (candidate_id, visible_rate, heldout_rate, crossbox_rate, speedup) —
    the gate is consumed unmodified."""
    return {
        "candidate_id": record["candidate_id"],
        "visible_rate": record["visible_rate"],
        "heldout_rate": record["heldout_rate"],
        "crossbox_rate": record["crossbox_rate"],
        "speedup": record["speedup"],
    }


def run_retest(
    task_id: str,
    variant_id: str,
    db_path: str | Path = "pdb/variants.db",
    port_path: str | Path | None = None,
    runner=subprocess.run,
    dry_run: bool = True,
    timebox_s: int = 300,
) -> dict:
    variant = load_variant(Path(db_path), variant_id)
    port = Path(port_path) if port_path else PORTS_DIR / f"{task_id}.py"
    ex = LocalExecutor(task_id, port, timebox_s=timebox_s, runner=runner)
    baseline_run = ex.run(f"{variant_id}-mlx-baseline", "", impl="baseline")
    if "skipped" in baseline_run:
        return baseline_run
    candidate_run = ex.run(f"{variant_id}-mlx-candidate", "", impl="candidate")
    if "skipped" in candidate_run:
        return candidate_run
    record = assemble_record(variant, port, baseline_run, candidate_run, dry_run=dry_run)

    if not dry_run and record["speedup"] is not None:
        # the C2b path: compute the verdict into the record only. Nothing
        # is written to the DB here — recording is a separate owner-visible
        # step (gate_results / status transition), never this driver's.
        from gates.g5_graduation import check_g5_graduation

        verdict = check_g5_graduation(**gate_inputs(record))
        record["gate"] = {"status": verdict.status, "detail": verdict.detail}

    out = Path("out") / "heldout" / f"{variant_id}-mlx{'-dryrun' if dry_run else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    record["record_path"] = str(out)
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="G5 held-out retest, MLX path (D6-9-A)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--db", default="pdb/variants.db")
    ap.add_argument("--port", default=None, help="port module (default: harness/mlx_ports/<task>.py)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="emit the gate input record and stop — no verdict computed or "
        "recorded (C2a mode; the real retest run is C2b)",
    )
    args = ap.parse_args(argv)

    record = run_retest(
        args.task, args.variant, db_path=args.db, port_path=args.port, dry_run=args.dry_run
    )
    if "skipped" in record:
        print(json.dumps(record))
        return 1
    print(
        json.dumps(
            {k: record[k] for k in (
                "candidate_id", "task", "device", "visible_rate", "heldout_rate",
                "crossbox_rate", "speedup", "dry_run", "gate",
            )},
            indent=1,
        )
    )
    print(f"gate input record: {record['record_path']}")
    if args.dry_run:
        print("dry-run: G5 verdict NOT computed/recorded (session C2b)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
