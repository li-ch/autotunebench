"""Task 5.3a ingest-rejection tests: an out-of-protocol result (e.g. no
paired seeds) CANNOT enter the DB at store.new_variant; well-formed results
of both kinds still ingest; measurement-less records (exec/gate failures)
remain admissible — gates never judge empty measurements."""

from pdb import store
from pdb.ingest_validate import IngestRejected, validate_result

import pytest

GATES = {
    k: {"status": "pass", "detail": "", "checked_at": "2026-09-15T00:00:00Z"}
    for k in ("G1", "G2", "G3", "G4", "G5")
}


def engine_result(seeds=(101, 202), tpot=("p50", "p95", "p99")):
    """The engine harness result shape (harness/engine_bench.py main())."""
    pct = {p: (1.0 if p == "p50" else 2.0) for p in tpot}
    cfg = {
        "launch_config": {"max_num_seqs": 32, "spec_method": "ngram"},
        "ttft_ms": dict(pct),
        "tpot_ms": dict(pct),
        "cross_seed_std": 0.009,
    }
    return {
        "task_id": "spec_decode_pilot",
        "correctness": {"passed_shapes": 1, "total_shapes": 1, "max_abs_err": 0.0},
        "timing": {"p50_ms": 3036.0, "speedup_vs_baseline": 1.004, "repeats": 32},
        "engine": {"configs": [cfg], "seeds": list(seeds)},
        "hw_fingerprint": {"hostname": "dgx-spark-1"},
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": list(seeds),
    }


KERNEL_RESULT = {
    "task_id": "gelu_tune",
    "correctness": {"passed_shapes": 5, "total_shapes": 5, "max_abs_err": 0.0},
    "timing": {
        "cand_ms": 2.44,
        "ref_ms": 4.98,
        "speedup_vs_baseline": 2.03,
        "repeats": 100,
        "p50_ms": 2.44,
    },
    "hw_fingerprint": {"hostname": "dgx-spark-1"},
    "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
    "seeds": None,  # kernel tasks report no seeds (kernel_bench.py)
}


def _insert(conn, result, kind, *, task="t"):
    return store.new_variant(
        conn,
        task_id=task,
        diff="+x",
        semantic_delta="d",
        metrics={},
        hw_fingerprint={},
        gate_results=GATES,
        cost_usd=0.0,
        gpu_seconds=1.0,
        llm_queries=1,
        result=result,
        kind=kind,
    )


def _count(conn):
    return conn.execute("SELECT COUNT(*) FROM variants").fetchone()[0]


# --- MUST-reject (a): paired seeds ---------------------------------------


def test_engine_result_without_paired_seeds_cannot_enter_db(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    with pytest.raises(IngestRejected, match="paired seeds"):
        _insert(conn, engine_result(seeds=(7,)), "engine")
    assert _count(conn) == 0  # nothing entered — rejection happened at ingest


def test_engine_result_missing_seeds_key_rejected(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    result = engine_result()
    del result["seeds"]
    del result["engine"]["seeds"]
    with pytest.raises(IngestRejected, match="paired seeds"):
        _insert(conn, result, "engine")
    assert _count(conn) == 0


def test_engine_shape_detected_without_kind_rejects_bad_seeds(tmp_path):
    """Structural detection: an engine-shaped result is caught even when the
    caller does not pass kind (defense against metadata-less ingestion)."""
    conn = store.connect(tmp_path / "v.db")
    result = engine_result(seeds=(202,))  # only one of the paired seeds
    with pytest.raises(IngestRejected, match="paired seeds"):
        _insert(conn, result, None)
    assert _count(conn) == 0


# --- MUST-reject (b): percentile fields for the kind ----------------------


def test_engine_result_missing_percentiles_rejected(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    with pytest.raises(IngestRejected, match="p95"):
        _insert(conn, engine_result(tpot=("p50", "p99")), "engine")
    assert _count(conn) == 0


def test_timing_without_p50_rejected_for_both_kinds(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    result = engine_result()
    del result["timing"]["p50_ms"]
    with pytest.raises(IngestRejected, match="p50_ms"):
        _insert(conn, result, "engine")
    kernel = dict(KERNEL_RESULT, timing={"speedup_vs_baseline": 1.1})
    with pytest.raises(IngestRejected, match="p50_ms"):
        _insert(conn, kernel, "kernel")
    assert _count(conn) == 0


# --- well-formed results still ingest --------------------------------------


def test_wellformed_engine_result_ingests(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    vid = _insert(conn, engine_result(), "engine", task="spec_decode_pilot")
    assert _count(conn) == 1 and len(vid) > 0


def test_wellformed_kernel_result_ingests(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    vid = _insert(conn, dict(KERNEL_RESULT), "kernel", task="gelu_tune")
    assert _count(conn) == 1 and len(vid) > 0


def test_measurementless_records_still_ingest(tmp_path):
    """Exec failures / gate rejects carry no measurement: audit trail, not
    data — the validator never blocks them (protocol-notes 2026-09-11)."""
    conn = store.connect(tmp_path / "v.db")
    assert _insert(conn, {}, "engine")  # empty harness_result
    assert _insert(conn, None, "engine")  # legacy caller: no result passed
    assert _insert(
        conn, {"timing": None, "correctness": {"passed_shapes": 0, "total_shapes": 5}}, "kernel"
    )
    assert _count(conn) == 3


# --- validator directly (unit level) ---------------------------------------


def test_validate_result_reads_frozen_protocol():
    """The paired seeds / percentiles come from config/protocol.yaml, not
    from code constants — the freeze is the single source."""
    proto = __import__("pdb.ingest_validate", fromlist=["load_protocol"]).load_protocol()
    assert proto["timing"]["engine"]["paired_seeds"] == [101, 202]
    assert proto["timing"]["percentiles"] == [50, 95, 99]
    validate_result(engine_result(), "engine")  # no raise


# --- MLX held-out device results (C2a chunk 2; D6-9-A) ----------------------
# The DB boundary must not discriminate on device: an MLX-produced artifact
# in the exact kernel_bench_mlx.main() shape (C1 c3_result_equivalent.json
# precedent) ingests as a kernel result. Synthetic here so this test stays
# mlx-free; the backend's own tests feed the real artifact.


def mlx_kernel_result():
    """harness/kernel_bench_mlx.py main() output shape (additive fields:
    device_backend, timing p95/p99, mlx transparency block)."""
    return {
        "task_id": "gelu_tune",
        "device_backend": "mlx",
        "correctness": {"passed_shapes": 5, "total_shapes": 5, "max_abs_err": 4.77e-07},
        "timing": {
            "cand_ms": 10.9,
            "ref_ms": 14.2,
            "speedup_vs_baseline": 1.3027,
            "repeats": 100,
            "p50_ms": 10.9,
            "p95_ms": 12.4,
            "p99_ms": 13.1,
        },
        "hw_fingerprint": {
            "gpu": "Apple M5 Max", "sm": None, "hostname": "m5-max",
            "arch": "applegpu_g17s", "metal": True, "mlx": "0.32.2",
        },
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": None,
        "mlx": {"port": "harness/mlx_ports/gelu_tune.py", "impl": "candidate",
                "mode": "flush", "warmup": 25, "rep": 100, "flush_bytes": 268435456,
                "sync": "mx.eval barrier + perf_counter_ns"},
    }


def test_mlx_kernel_result_ingests(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    vid = _insert(conn, mlx_kernel_result(), "kernel", task="gelu_tune")
    assert _count(conn) == 1 and len(vid) > 0


def test_mlx_result_structurally_classified_kernel_without_kind(tmp_path):
    """seeds=None and no "engine" key: the fallback classifier routes the
    MLX artifact to the kernel rules even without caller metadata."""
    conn = store.connect(tmp_path / "v.db")
    _insert(conn, mlx_kernel_result(), None, task="gelu_tune")
    assert _count(conn) == 1


def test_mlx_result_mislabeled_engine_still_needs_paired_seeds(tmp_path):
    """Calling an MLX result 'engine' does not weaken the MUST-reject."""
    conn = store.connect(tmp_path / "v.db")
    with pytest.raises(IngestRejected, match="paired seeds"):
        _insert(conn, mlx_kernel_result(), "engine", task="gelu_tune")
    assert _count(conn) == 0


def test_mlx_result_without_p50_rejected(tmp_path):
    conn = store.connect(tmp_path / "v.db")
    result = mlx_kernel_result()
    del result["timing"]["p50_ms"]
    with pytest.raises(IngestRejected, match="p50_ms"):
        _insert(conn, result, "kernel", task="gelu_tune")
    assert _count(conn) == 0
