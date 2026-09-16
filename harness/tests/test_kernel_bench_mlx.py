"""MLX kernel backend tests (Phase 6 Track C, C2a chunk 1).

Run on the Mac with the repo venv (mlx==0.32.2 pinned; importorskip keeps
suites on mlx-less environments green-by-skip). Gelu ports and shapes come
verbatim from the C1 spike (experiments/mlx_probe/{correctness,timing}_
probe.py; experiments/gelu_tune/task.yaml)."""

import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")

import yaml

from harness.kernel_bench_mlx import (
    check_correctness,
    do_bench_mlx,
    fair_timing,
    hw_fingerprint,
    load_port,
    main,
    randn,
)

# -- gelu ports (C1 probe formulations, verbatim) --------------------------
A, B = 0.7978845608028654, 0.044715


def gelu_reference_mlx(x):
    """Port of experiments/gelu_tune/reference.py (F.gelu, tanh approx)."""
    inner = A * (x + B * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


def gelu_seed_mlx(x):
    """Port of task.py's naive seed candidate (identical formula)."""
    return gelu_reference_mlx(x)


def gelu_winner_mlx(x):
    """Port of pilot-best variant 01a09e4f's math-order tweak:
    tanh(z) = 1 - 2/(exp(2z)+1)."""
    x2 = x * x
    inner = A * (x + B * x * x2)
    e = mx.exp(2.0 * inner)
    t = 1.0 - 2.0 / (e + 1.0)
    return 0.5 * x * (1.0 + t)


# a self-contained port module, as a real retest would author it
PORT_SRC = f'''"""gelu_tune algorithm-level port (test fixture)."""
import mlx.core as mx

A, B = {A!r}, {B!r}


def reference(x):
    inner = A * (x + B * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


def baseline(x):
    return reference(x)  # task.py naive seed: identical tanh formulation


def candidate(x):
    x2 = x * x
    inner = A * (x + B * x * x2)
    e = mx.exp(2.0 * inner)
    t = 1.0 - 2.0 / (e + 1.0)
    return 0.5 * x * (1.0 + t)
'''

TASK = Path(__file__).resolve().parents[2] / "experiments" / "gelu_tune"


def task_cfg() -> dict:
    return yaml.safe_load((TASK / "task.yaml").read_text())


# -- correctness path ------------------------------------------------------


def test_check_correctness_gelu_task_shapes():
    """The C1 spike's gelu check, on the task.yaml shapes verbatim."""
    cfg = task_cfg()
    for cand in (gelu_seed_mlx, gelu_winner_mlx):
        res = check_correctness(
            cand,
            gelu_reference_mlx,
            [tuple(s) for s in cfg["shapes"]],
            cfg["atol"],
            cfg["rtol"],
        )
        assert res["passed_shapes"] == res["total_shapes"] == 5
        assert res["max_abs_err"] <= 5e-7  # C1 measured <= 4.77e-07


def test_check_correctness_flags_bad_impl():
    res = check_correctness(
        lambda x: x * 99.0, gelu_reference_mlx, [(64, 4096), (256, 4096)], 0.01, 0.01
    )
    assert res["passed_shapes"] == 0 and res["total_shapes"] == 2
    assert res["max_abs_err"] > 1.0


def test_allclose_semantics_matches_torch_boundary():
    """|a-b| <= atol + rtol*|b| — boundary-true, above-false (C1 probe)."""
    atol = rtol = 0.01
    b = mx.array([10.0, 10.0])
    at_boundary = mx.array([10.11, 10.11])  # diff == atol + rtol*|b|
    above = mx.array([10.12, 10.12])
    assert bool(mx.allclose(at_boundary, b, atol=atol, rtol=rtol))
    assert not bool(mx.allclose(above, b, atol=atol, rtol=rtol))


def test_randn_deterministic_per_seed():
    assert mx.array_equal(randn((8, 8), seed=3), randn((8, 8), seed=3))
    assert not mx.array_equal(randn((8, 8), seed=3), randn((8, 8), seed=4))


# -- timing path -----------------------------------------------------------


def test_do_bench_mlx_returns_rep_positive_samples():
    samples = do_bench_mlx(lambda: gelu_winner_mlx(randn((512, 512))), warmup=2, rep=5)
    assert len(samples) == 5 and all(s > 0 for s in samples)


@pytest.mark.parametrize("mode", ["hot", "flush", "clear_cache"])
def test_do_bench_mlx_modes_run(mode):
    samples = do_bench_mlx(lambda: mx.abs(randn((256, 256))), warmup=1, rep=3, mode=mode)
    assert len(samples) == 3


def test_fair_timing_contract_and_frozen_percentiles():
    t = fair_timing(gelu_winner_mlx, gelu_reference_mlx, (1024, 1024), warmup=3, rep=20)
    # frozen kernel-result timing keys (kernel_bench.fair_timing parity):
    for k in ("cand_ms", "ref_ms", "speedup_vs_baseline", "repeats", "p50_ms"):
        assert k in t
    # additive frozen-pset percentiles on the candidate:
    assert t["p95_ms"] >= t["p50_ms"] and t["p99_ms"] >= t["p95_ms"]
    assert t["repeats"] == 20
    assert t["speedup_vs_baseline"] == t["ref_ms"] / t["cand_ms"]
    assert 0.25 < t["speedup_vs_baseline"] < 4.0  # identical-ish impls, loose


def test_hw_fingerprint_carries_mlx_identity():
    from importlib import metadata

    fp = hw_fingerprint()
    assert fp["gpu"] == "Apple M5 Max"  # the sanctioned D6-9-A device
    assert fp["sm"] is None  # no CUDA compute-capability analog
    assert fp["arch"] == "applegpu_g17s"
    assert fp["metal"] is True
    assert fp["mlx"] == metadata.version("mlx") == "0.32.2"  # C1: pin the version
    assert fp["hostname"]


# -- main(): frozen result-JSON contract + port loading ---------------------


def test_load_port_requires_reference_and_candidate(tmp_path):
    bad = tmp_path / "bad_port.py"
    bad.write_text("candidate = lambda x: x\n")  # no reference
    with pytest.raises(SystemExit, match="missing callable reference"):
        load_port(bad)


def test_main_result_contract_and_ingest_acceptance(tmp_path):
    port = tmp_path / "gelu_port.py"
    port.write_text(PORT_SRC)
    out = tmp_path / "out" / "result.json"
    result = main(
        ["--task", "gelu_tune", "--port", str(port), "--out", str(out),
         "--warmup", "2", "--rep", "5"]
    )
    # exact frozen contract keys (kernel_bench.py main()):
    assert {"task_id", "correctness", "timing", "hw_fingerprint", "flags",
            "seeds"} <= set(result)
    assert result["task_id"] == "gelu_tune"
    assert result["seeds"] is None
    assert result["correctness"]["passed_shapes"] == 5
    assert result["timing"]["p50_ms"] > 0
    assert result["device_backend"] == "mlx"
    assert result["mlx"]["impl"] == "candidate"
    assert json.loads(out.read_text()) == result  # artifact == return value


def test_main_impl_baseline_selection(tmp_path):
    """--impl baseline measures the port's baseline callable (the
    per-device re-derivation run)."""
    port = tmp_path / "gelu_port.py"
    port.write_text(PORT_SRC)
    out = tmp_path / "out" / "baseline.json"
    result = main(
        ["--task", "gelu_tune", "--port", str(port), "--out", str(out),
         "--impl", "baseline", "--warmup", "2", "--rep", "3"]
    )
    assert result["mlx"]["impl"] == "baseline"
    assert result["correctness"]["passed_shapes"] == 5
    assert result["timing"]["p50_ms"] > 0


def test_main_result_passes_ingest_validation(tmp_path):
    """C1 §3: an MLX-produced artifact is ACCEPTED by the live DB boundary."""
    from pdb.ingest_validate import IngestRejected, validate_result

    port = tmp_path / "gelu_port.py"
    port.write_text(PORT_SRC)
    result = main(
        ["--task", "gelu_tune", "--port", str(port),
         "--out", str(tmp_path / "out" / "r.json"), "--warmup", "2", "--rep", "3"]
    )
    validate_result(result, kind="kernel")  # must not raise
    broken = {"timing": {k: v for k, v in result["timing"].items() if k != "p50_ms"}}
    with pytest.raises(IngestRejected, match="p50_ms"):
        validate_result(broken, kind="kernel")


def test_script_mode_invocation(tmp_path):
    """Regression (found by the C2a dry-run): `python harness/
    kernel_bench_mlx.py ...` as a SCRIPT must resolve the harness.*
    imports itself — this is how LocalExecutor dispatches it."""
    import subprocess
    import sys

    port = tmp_path / "gelu_port.py"
    port.write_text(PORT_SRC)
    out = tmp_path / "out" / "result.json"
    harness = Path(__file__).resolve().parents[1] / "kernel_bench_mlx.py"
    p = subprocess.run(
        [sys.executable, str(harness), "--task", "gelu_tune", "--port", str(port),
         "--out", str(out), "--warmup", "2", "--rep", "3"],
        capture_output=True, text=True, timeout=300,
    )
    assert p.returncode == 0, p.stderr[-2000:]
    result = json.loads(out.read_text())
    assert result["correctness"]["passed_shapes"] == 5
    assert result["timing"]["p50_ms"] > 0
