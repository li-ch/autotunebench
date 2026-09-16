"""LocalExecutor tests (Phase 6 Track C, C2a chunk 2) — Mac-local contract
parity with SSHExecutor.run, with a fake runner (no real subprocesses).

The fake runner convention: a callable with subprocess.run's signature
that dispatches on the command — the harness invocation writes the out
JSON and returns rc 0; probe commands (mlx import / pmset) return canned
results."""

import json
import subprocess
from pathlib import Path

from orchestrator.local_executor import HARNESS_MLX, LocalExecutor

MLX_RESULT = {
    "task_id": "gelu_tune",
    "device_backend": "mlx",
    "correctness": {"passed_shapes": 5, "total_shapes": 5, "max_abs_err": 4.7e-07},
    "timing": {
        "cand_ms": 10.9, "ref_ms": 14.2, "speedup_vs_baseline": 1.3,
        "repeats": 100, "p50_ms": 10.9, "p95_ms": 12.0, "p99_ms": 13.1,
    },
    "hw_fingerprint": {"gpu": "Apple M5 Max", "sm": None, "hostname": "mac"},
    "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
    "seeds": None,
}


def fake_runner(harness_results, probe_rc=0, ac_power="AC Power"):
    """harness_results: list of result dicts (or None for exec failure),
    consumed one per harness invocation."""
    state = {"harness_calls": 0, "probe_calls": 0, "cmds": []}

    def run(cmd, capture_output=True, text=True, timeout=None):
        state["cmds"].append(list(cmd))
        if cmd[0] == "pmset":
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Now drawing from '{ac_power}'")
        if cmd[1:2] == ["-c"] and "import mlx.core" in cmd:
            state["probe_calls"] += 1
            return subprocess.CompletedProcess(cmd, probe_rc, stdout="", stderr="")
        # the harness invocation: write the out JSON, then report rc
        out_idx = cmd.index("--out") + 1
        out = Path(cmd[out_idx])
        res = harness_results[state["harness_calls"]]
        state["harness_calls"] += 1
        if res is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res))
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="boom")

    run.state = state
    return run


def make_exec(tmp_path, monkeypatch, harness_results, **kw):
    monkeypatch.chdir(tmp_path)  # out/<candidate_id>/ lands in tmp
    port = tmp_path / "port.py"
    port.write_text("import mlx.core as mx\nreference = candidate = lambda x: x\n")
    runner = fake_runner(harness_results)
    return LocalExecutor("gelu_tune", port, runner=runner, python_exe="pythonX", **kw), runner


# -- happy path: result envelope parity with SSHExecutor.run ---------------


def test_run_returns_harness_result_envelope(tmp_path, monkeypatch):
    ex, runner = make_exec(tmp_path, monkeypatch, [dict(MLX_RESULT)])
    res = ex.run("cid-1", "")
    assert res["harness_result"]["device_backend"] == "mlx"
    assert res["exit_code"] == 0
    assert res["wall_s"] >= 0
    assert "stderr" in res and "stdout" in res
    # pre-flight replacements are recorded in the envelope
    assert res["preflight"]["ac_power"] == "AC Power"
    assert "box_quiet" in res["preflight"]["replacements"]
    # command shape: [python, harness_mlx, --task, --port, --out, --impl]
    hcmd = next(c for c in runner.state["cmds"] if str(HARNESS_MLX) in c)
    assert hcmd[hcmd.index("--task") + 1] == "gelu_tune"
    assert hcmd[hcmd.index("--impl") + 1] == "candidate"
    assert hcmd[hcmd.index("--out") + 1].startswith("out/cid-1")


def test_run_impl_override_selects_baseline(tmp_path, monkeypatch):
    ex, runner = make_exec(tmp_path, monkeypatch, [dict(MLX_RESULT)])
    ex.run("cid-b", "", impl="baseline")
    hcmd = next(c for c in runner.state["cmds"] if str(HARNESS_MLX) in c)
    assert hcmd[hcmd.index("--impl") + 1] == "baseline"


# -- baseline injection: per-device re-derivation semantics -----------------


def test_baseline_injection_mirrors_ssh_executor(tmp_path, monkeypatch):
    first, second = dict(MLX_RESULT), dict(MLX_RESULT)
    first["timing"] = {**first["timing"], "p50_ms": 10.0}
    second["timing"] = {**second["timing"], "p50_ms": 5.0}
    ex, _ = make_exec(tmp_path, monkeypatch, [first, second])
    r1 = ex.run("cid-1", "")
    assert r1["harness_result"]["timing"]["speedup_vs_baseline"] == 1.0  # sets baseline
    assert ex.baseline_ms == 10.0
    r2 = ex.run("cid-2", "")
    assert r2["harness_result"]["timing"]["speedup_vs_baseline"] == 2.0  # ratio
    assert ex.baseline_ms == 10.0  # baseline never drifts


def test_failed_run_does_not_set_baseline(tmp_path, monkeypatch):
    ok = dict(MLX_RESULT)
    ex, _ = make_exec(tmp_path, monkeypatch, [None, ok])
    r1 = ex.run("cid-1", "")
    assert r1["exit_code"] == 3 and "harness_result" not in r1
    assert ex.baseline_ms is None
    r2 = ex.run("cid-2", "")
    assert r2["harness_result"]["timing"]["speedup_vs_baseline"] == 1.0


# -- timebox: local analog of the remote `timeout` rc-124 -------------------


def test_timebox_expiry_maps_to_rc124_shape(tmp_path, monkeypatch):
    def run(cmd, capture_output=True, text=True, timeout=None):
        if str(HARNESS_MLX) in cmd:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout="Now drawing from 'AC Power'")

    monkeypatch.chdir(tmp_path)
    port = tmp_path / "port.py"
    port.write_text("reference = candidate = lambda x: x\n")
    ex = LocalExecutor("gelu_tune", port, runner=run, python_exe="pythonX", timebox_s=10)
    res = ex.run("cid-t", "")
    assert res["exit_code"] == 124
    assert "harness_result" not in res
    assert "timebox" in res["stderr"]
    assert res["timebox_expired"] is True
    assert ex.baseline_ms is None


# -- pre-flight skips -------------------------------------------------------


def test_missing_port_module_skips_without_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ex = LocalExecutor("gelu_tune", tmp_path / "nope.py", runner=fake_runner([]),
                       python_exe="pythonX")
    res = ex.run("cid-s", "")
    assert res == {"skipped": f"port module missing: {tmp_path / 'nope.py'}"}


def test_mlx_unimportable_skips(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    port = tmp_path / "port.py"
    port.write_text("reference = candidate = lambda x: x\n")
    ex = LocalExecutor("gelu_tune", port, runner=fake_runner([], probe_rc=1),
                       python_exe="pythonX")
    res = ex.run("cid-s", "")
    assert "skipped" in res and "mlx.core" in res["skipped"]
