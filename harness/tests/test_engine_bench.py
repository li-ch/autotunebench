"""Engine-harness protocol tests (stub-based, Mac-runnable)."""

import importlib.util
import sys
from pathlib import Path

import pytest

from harness import engine_bench
from harness.engine_bench import (
    build_flags,
    build_flags_sglang,
    select_engine,
)
from harness.engine_bench_core import (
    FlushTracker,
    ProtocolViolation,
    bench_config,
    cross_seed_std,
    gen_workload,
    percentiles,
)


def test_measure_without_flush_aborts():
    t = FlushTracker()
    with pytest.raises(ProtocolViolation, match="warm-cache injection"):
        bench_config(
            "cfg", [101], lambda seed: {"ttft_s": [0.1], "total_s": [0.2], "tokens_out": 8}, t
        )


def test_flush_then_measure_passes():
    t = FlushTracker()
    t.mark("cfg", 101)
    r = bench_config(
        "cfg", [101], lambda seed: {"ttft_s": [0.1], "total_s": [0.2], "tokens_out": 8}, t
    )
    assert r["launch_config"] == "cfg"
    assert set(r["ttft_ms"]) == {"p50", "p95", "p99"}
    assert r["cross_seed_std"] == 0.0  # single seed


def test_flush_is_per_config_and_seed():
    t = FlushTracker()
    t.mark("cfg-a", 101)
    with pytest.raises(ProtocolViolation):
        bench_config("cfg-b", [101], lambda s: {"ttft_s": [], "total_s": [], "tokens_out": 0}, t)
    with pytest.raises(ProtocolViolation):
        bench_config("cfg-a", [202], lambda s: {"ttft_s": [], "total_s": [], "tokens_out": 0}, t)


def test_paired_seeds_deterministic_and_distinct():
    a1 = gen_workload(101, 4, 16)
    a2 = gen_workload(101, 4, 16)
    b = gen_workload(202, 4, 16)
    assert a1 == a2 and a1 != b


def test_percentiles_basic():
    xs = [1.0] * 95 + [10.0] * 5
    p = percentiles(xs)
    assert p["p50"] == 1.0 and p["p95"] == 1.0 and p["p99"] == 10.0


def test_cross_seed_std_positive_when_seeds_disagree():
    assert cross_seed_std([1.0, 1.0]) == 0.0
    # sample stdev of [1.0, 1.2] = 0.1*sqrt(2); mean = 1.1
    assert cross_seed_std([1.0, 1.2]) == pytest.approx(0.1 * 2**0.5 / 1.1, rel=0.01)


def test_bench_config_reports_cross_seed_std():
    t = FlushTracker()
    t.mark("cfg", 101)
    t.mark("cfg", 202)
    by_seed = {101: [0.10, 0.10], 202: [0.12, 0.12]}

    def measure(seed):
        totals = by_seed[seed]
        return {"ttft_s": [0.01, 0.01], "total_s": totals, "tokens_out": 16}

    r = bench_config("cfg", [101, 202], measure, t)
    assert r["cross_seed_std"] > 0
    assert r["throughput_tok_s"] > 0


# -- B3: engine backend selection + regression pins --------------------------

VLLM_SPEC = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "base_flags": {
        "--max-model-len": "4096",
        "--gpu-memory-utilization": "0.85",
        "--port": "8299",
    },
}

SGLANG_SPEC = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "base_flags": {
        "--context-length": "4096",
        "--mem-fraction-static": "0.85",
        "--host": "127.0.0.1",
        "--port": "8299",
    },
}


def test_select_engine_default_is_vllm():
    assert select_engine({}) == "vllm"
    assert select_engine({"engine": "vllm"}) == "vllm"
    assert select_engine({"engine": "sglang"}) == "sglang"


def test_select_engine_unknown_fails_fast():
    with pytest.raises(SystemExit, match="unknown engine 'tensorrt'"):
        select_engine({"engine": "tensorrt"})


def _capture_spawn(monkeypatch):
    """Capture spawn_engine's argv/env without spawning anything."""
    captured = {}

    class _Proc:
        pid = 4242

    def fake_popen(argv, env=None, stdout=None, stderr=None):
        captured["argv"] = list(argv)
        captured["env"] = env
        return _Proc()

    monkeypatch.setattr(engine_bench.subprocess, "Popen", fake_popen)
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    return captured


def test_vllm_spawn_argv_regression_pin(monkeypatch):
    """Byte-identical to the pre-B3 vLLM command path: module, --model,
    --port from PORT, then flags in dict order. The duplicate --port is
    pre-existing behavior (spec_decode_pilot base_flags carries it) and is
    part of the pin."""
    captured = _capture_spawn(monkeypatch)
    flags = build_flags(VLLM_SPEC, {"max_num_seqs": 64, "spec_method": "ngram", "spec_tokens": 6})
    engine_bench.spawn_engine(VLLM_SPEC["model"], flags)
    assert captured["argv"] == [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        "Qwen/Qwen2.5-7B-Instruct",
        "--port",
        "8299",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        "--port",
        "8299",
        "--max-num-seqs",
        "64",
        "--spec-method",
        "ngram",
        "--spec-tokens",
        "6",
    ]
    assert captured["env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert captured["env"]["HF_HUB_DISABLE_XET"] == "1"


def test_vllm_flag_translation_regression_pin():
    # order-pinned: dict insertion order is the spawn argv order
    assert list(build_flags(VLLM_SPEC, {"max_num_seqs": 32}).items()) == [
        ("--max-model-len", "4096"),
        ("--gpu-memory-utilization", "0.85"),
        ("--port", "8299"),
        ("--max-num-seqs", "32"),
    ]
    # spec_method none: no speculative flags at all
    assert not [k for k in build_flags(VLLM_SPEC, {"spec_method": "none"}) if "spec" in k]
    # draft_model pulls --spec-model from the task spec; default spec_tokens 4
    got = build_flags(VLLM_SPEC, {"spec_method": "draft_model"})
    assert got["--spec-model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert got["--spec-tokens"] == "4"


def test_sglang_flag_mapping():
    lc = {
        "speculative_algorithm": "NGRAM",
        "speculative_num_steps": 3,
        "schedule_policy": "lpm",
        "chunked_prefill_size": 4096,
        "max_running_requests": 16,
    }
    assert build_flags_sglang(SGLANG_SPEC, lc) == [
        "--context-length",
        "4096",
        "--mem-fraction-static",
        "0.85",
        "--host",
        "127.0.0.1",
        "--port",
        "8299",
        "--speculative-algorithm",
        "NGRAM",
        "--speculative-num-steps",
        "3",
        "--schedule-policy",
        "lpm",
        "--chunked-prefill-size",
        "4096",
        "--max-running-requests",
        "16",
    ]
    # `none` sentinel omits the speculative pair; defaults match the task base
    assert build_flags_sglang(SGLANG_SPEC, {"speculative_algorithm": "none"}) == [
        "--context-length",
        "4096",
        "--mem-fraction-static",
        "0.85",
        "--host",
        "127.0.0.1",
        "--port",
        "8299",
        "--schedule-policy",
        "fcfs",
        "--chunked-prefill-size",
        "8192",
        "--max-running-requests",
        "32",
    ]


def test_sglang_flag_mapping_matches_b2_shim():
    """In-harness translation == the B2 client-shim translation that ran the
    pinned image live (client_shim.build_flags)."""
    shim_path = (
        Path(engine_bench.__file__).resolve().parents[1]
        / "experiments"
        / "sglang_sched_pilot"
        / "client_shim.py"
    )
    spec = importlib.util.spec_from_file_location("b2_client_shim", shim_path)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    for lc in (
        {"speculative_algorithm": "none"},
        {"speculative_algorithm": "NGRAM", "speculative_num_steps": 4},
        {"schedule_policy": "dfs-weight", "chunked_prefill_size": 2048, "max_running_requests": 64},
    ):
        assert build_flags_sglang(SGLANG_SPEC, lc) == shim.build_flags(SGLANG_SPEC, lc)


def test_sglang_spawn_argv(monkeypatch):
    captured = _capture_spawn(monkeypatch)
    flags = build_flags_sglang(SGLANG_SPEC, {"speculative_algorithm": "none"})
    engine_bench.spawn_engine(SGLANG_SPEC["model"], flags, "sglang")
    assert captured["argv"][:9] == [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--host",
        "127.0.0.1",
        "--port",
        "8299",
        "--model",
        "Qwen/Qwen2.5-7B-Instruct",
    ]
    assert captured["argv"][9:] == flags  # mapped flags ride after the core
    assert "VLLM_SERVER_DEV_MODE" not in captured["env"]  # sglang never gets vLLM env


def _mock_transport(monkeypatch, responses):
    """Mock http.client.HTTPConnection inside the harness: each request pops
    one (status, body) response; returns the recorded (method, route) calls."""
    calls = []

    class FakeResponse:
        def __init__(self, status, body):
            self.status, self._body = status, body

        def read(self):
            return self._body

    class FakeConn:
        def __init__(self, host, port, timeout=None):
            pass

        def request(self, method, route):
            calls.append((method, route))
            self._resp = FakeResponse(*responses.pop(0))

        def getresponse(self):
            return self._resp

        def close(self):
            pass

    monkeypatch.setattr(engine_bench.http.client, "HTTPConnection", FakeConn)
    monkeypatch.setattr(engine_bench.time, "sleep", lambda s: None)
    return calls


def test_flush_route_selection_per_engine(monkeypatch):
    calls = _mock_transport(monkeypatch, [(200, b'{"success": true}')])
    engine_bench.flush_cache("vllm")
    assert calls == [("POST", "/reset_prefix_cache")]

    calls = _mock_transport(monkeypatch, [(200, b"Cache flushed.\nPlease check backend logs.")])
    engine_bench.flush_cache("sglang")
    assert calls == [("POST", "/flush_cache")]


def test_flush_vllm_requires_success_json(monkeypatch):
    # a vLLM 200 without {"success": true} is NOT a flush — retry, then abort
    calls = _mock_transport(monkeypatch, [(200, b'{"success": false}')] * 5)
    with pytest.raises(SystemExit, match="/reset_prefix_cache"):
        engine_bench.flush_cache("vllm")
    assert len(calls) == 5


def test_flush_sglang_retries_then_aborts(monkeypatch):
    # sglang 400 (flush refused while requests hold entries) retries, then aborts
    calls = _mock_transport(monkeypatch, [(400, b"Flush cache failed.")] * 5)
    with pytest.raises(SystemExit, match="/flush_cache"):
        engine_bench.flush_cache("sglang")
    assert len(calls) == 5
