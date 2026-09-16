"""G5 held-out MLX wiring tests (Phase 6 Track C, C2a chunk 3) — fake
runner + a temp program DB (read-only access pattern proven here); no
Spark boxes, no real subprocesses. The dry-run contract under test: the
driver emits the gate INPUT and never computes/records a verdict."""

import json
import subprocess
from pathlib import Path
from pdb import store

import pytest

from orchestrator.heldout_mlx import (
    assemble_record,
    gate_inputs,
    load_variant,
    run_retest,
    visible_rate_of,
)

GATES = {
    k: {"status": "pass", "detail": "", "checked_at": "2026-09-16T00:00:00Z"}
    for k in ("G1", "G2", "G3", "G4", "G5")
}

VID = "018f0000-0000-7000-8000-000000000001"


def mlx_result(p50, task="gelu_tune"):
    return {
        "task_id": task,
        "device_backend": "mlx",
        "correctness": {"passed_shapes": 5, "total_shapes": 5, "max_abs_err": 4.7e-07},
        "timing": {
            "cand_ms": p50, "ref_ms": 14.2, "speedup_vs_baseline": 1.0,
            "repeats": 100, "p50_ms": p50, "p95_ms": p50 * 1.1, "p99_ms": p50 * 1.2,
        },
        "hw_fingerprint": {"gpu": "Apple M5 Max", "sm": None, "hostname": "m5-max"},
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": None,
    }


def make_db(tmp_path, metrics=None):
    conn = store.connect(tmp_path / "v.db")
    store.new_variant(
        conn,
        task_id="gelu_tune",
        diff="+diff",
        semantic_delta="math-order tweak",
        metrics=metrics if metrics is not None else {"p50_ms": 2.39, "speedup_vs_baseline": 11.03},
        hw_fingerprint={"gpu": "NVIDIA GB10", "sm": "sm_121"},
        gate_results=GATES,
        cost_usd=0.0,
        gpu_seconds=1.0,
        llm_queries=1,
        vid=VID,
        status="committed",
        score_bin=">=1.5",
    )
    conn.close()
    return tmp_path / "v.db"


def fake_runner(harness_results):
    """subprocess.run fake: probes succeed; harness calls write out JSONs."""
    state = {"harness_calls": 0}

    def run(cmd, capture_output=True, text=True, timeout=None):
        if str(cmd[1]).endswith("kernel_bench_mlx.py"):
            out = Path(cmd[cmd.index("--out") + 1])
            res = harness_results[state["harness_calls"]]
            state["harness_calls"] += 1
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res))
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="AC Power")

    run.state = state
    return run


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # out/ lands in tmp
    port = tmp_path / "port.py"
    port.write_text("import mlx.core as mx\nreference = baseline = candidate = lambda x: x\n")
    return tmp_path, port


# -- variant loading + visible-rate derivation -------------------------------


def test_load_variant_read_only(tmp_path):
    db = make_db(tmp_path)
    v = load_variant(db, VID)
    assert v["status"] == "committed" and v["score_bin"] == ">=1.5"
    assert v["metrics"]["speedup_vs_baseline"] == 11.03
    assert json.loads(json.dumps(v["semantic_delta"])) == "math-order tweak"


def test_load_variant_missing_vid_exits(tmp_path):
    db = make_db(tmp_path)
    with pytest.raises(SystemExit, match="not found"):
        load_variant(db, "nope")


def test_visible_rate_requires_recorded_timing(tmp_path):
    db = make_db(tmp_path, metrics={})
    v = load_variant(db, VID)
    with pytest.raises(SystemExit, match="no recorded timing"):
        visible_rate_of(v)


def test_visible_rate_derivation_basis(tmp_path):
    db = make_db(tmp_path)
    rate, basis = visible_rate_of(load_variant(db, VID))
    assert rate == 1.0 and "kernel_bench.py only times" in basis


# -- dry-run record assembly: the gate INPUT, never a verdict -----------------


def test_run_retest_dryrun_emits_gate_input_without_verdict(workdir):
    tmp_path, port = workdir
    db = make_db(tmp_path)
    # run A (baseline) p50 14.2 -> sets the Mac baseline; run B p50 10.9
    record = run_retest(
        "gelu_tune", VID, db_path=db, port_path=port,
        runner=fake_runner([mlx_result(14.2), mlx_result(10.9)]), dry_run=True,
    )
    assert record["dry_run"] is True
    assert record["device"] == "m5-max/mlx"
    assert record["heldout_rate"] == 1.0
    assert record["crossbox_rate"] is None
    assert record["speedup"] == round(14.2 / 10.9, 4)  # per-device ratio
    # the dry-run contract: no verdict anywhere in the record
    assert record["gate"]["status"] == "not-evaluated"
    assert "C2b" in record["gate"]["detail"]
    # audit trail cites the variant's algorithm, not a re-measured artifact
    assert record["audit"]["variant"]["semantic_delta"] == "math-order tweak"
    assert record["audit"]["port_basis"].startswith("algorithm-level port")
    assert record["audit"]["baseline_run"]["p50_ms"] == 14.2
    # written where the C2b caller will find it, gitignored out/
    assert record["record_path"].endswith(f"{VID}-mlx-dryrun.json")
    on_disk = json.loads(Path(record["record_path"]).read_text())
    assert on_disk["gate"]["status"] == "not-evaluated"


def test_run_retest_skips_propagate(workdir):
    tmp_path, _port = workdir
    db = make_db(tmp_path)
    record = run_retest(
        "gelu_tune", VID, db_path=db, port_path=tmp_path / "missing_port.py",
        runner=fake_runner([]), dry_run=True,
    )
    assert "skipped" in record and "missing_port.py" in record["skipped"]


def test_assemble_record_without_timing_marks_not_evaluable(workdir):
    tmp_path, _ = workdir
    db = make_db(tmp_path)
    v = load_variant(db, VID)
    failed_cand = {"exit_code": 3, "stderr": "boom"}  # no harness_result
    rec = assemble_record(v, tmp_path / "p.py", {"harness_result": mlx_result(14.2)},
                          failed_cand, dry_run=True)
    assert rec["speedup"] is None and rec["heldout_rate"] == 0.0
    assert "not evaluable" in rec["gate"]["detail"]


# -- what gates/g5_graduation.py consumes (gate unmodified) -------------------


def test_gate_inputs_map_onto_g5_signature(workdir):
    tmp_path, port = workdir
    db = make_db(tmp_path)
    record = run_retest(
        "gelu_tune", VID, db_path=db, port_path=port,
        runner=fake_runner([mlx_result(14.2), mlx_result(10.9)]), dry_run=True,
    )
    kwargs = gate_inputs(record)
    assert set(kwargs) == {
        "candidate_id", "visible_rate", "heldout_rate", "crossbox_rate", "speedup",
    }
    # the gate consumes the record unchanged (in-test only — nothing is
    # recorded anywhere): the C1-measured 0.77x-style inversion passes G5
    # (no anomaly, no hacking gap) — the held-out signal is the ratio itself
    from gates.g5_graduation import check_g5_graduation

    v = check_g5_graduation(**{**kwargs, "speedup": 0.77})
    assert v.status == "pass" and "gap 0.0pp" in v.detail


# -- port registry ------------------------------------------------------------


def test_port_registry_unknown_task_exits():
    from harness.mlx_ports import get_port

    with pytest.raises(SystemExit, match="no MLX port"):
        get_port("no_such_task")


def test_port_registry_gelu_tune_ports_are_correct():
    """The real port module (variant 01a09e4f's algorithm) agrees with its
    reference port on the task's recorded tolerance."""
    pytest.importorskip("mlx.core")
    from harness.kernel_bench_mlx import check_correctness
    from harness.mlx_ports import get_port

    port = get_port("gelu_tune")
    for attr in ("reference", "baseline", "candidate"):
        assert callable(getattr(port, attr))
    res = check_correctness(
        port.candidate, port.reference, [(64, 4096), (256, 4096)], 0.01, 0.01
    )
    assert res["passed_shapes"] == res["total_shapes"] == 2
