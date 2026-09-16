#!/usr/bin/env python3
"""Task-dir client shim (B2 smoke) — drives the pinned SGLang image under
the frozen engine-harness CLIENT protocol without touching harness code.

Why this exists (the exact gap, verified 2026-09-15 on spark-1): the
consume-only harness (harness/engine_bench.py) is vLLM-specific in three
load-bearing places — it spawns `python -m vllm.entrypoints.openai.api_server`
(absent in ar-engine:sglang: "No module named 'vllm'"), flushes via vLLM
v0.29's POST /reset_prefix_cache, and translates launch_config.yaml keys to
vLLM flag names (--max-num-seqs/--spec-method/--spec-tokens). None of those
is reachable from a task dir, so this shim reproduces the measurement side
here instead: loopback boot of sglang.launch_server with base_flags + the
launch_config translation, GET /v1/models health, POST /flush_cache
immediately before EVERY seed run, streaming /v1/completions over the
visible workload, paired seeds, tpot percentiles — the same rules as
engine_bench.py.

    docker run ... ar-engine:sglang python3 \
        experiments/sglang_sched_pilot/client_shim.py --out out/smoke_result.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.engine_bench_core import FlushTracker, bench_config

PORT = 8299


def wait_healthy(timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            conn.request("GET", "/v1/models")
            if conn.getresponse().status == 200:
                return
        except OSError:
            pass
        time.sleep(5)
    log = Path("/tmp/engine.log")
    tail = log.read_text()[-4000:] if log.exists() else "(no engine log)"
    raise SystemExit(f"sglang never became healthy; engine log tail:\n{tail}")


def flush_cache() -> None:
    """sglang's radix-cache flush (the fair-benchmarking equivalent of
    vLLM's /reset_prefix_cache). Retry — it can transiently fail while
    requests hold cache entries."""
    for attempt in range(5):
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
        conn.request("POST", "/flush_cache")
        r = conn.getresponse()
        body = r.read()
        conn.close()
        if r.status == 200:
            return
        time.sleep(2 + 2 * attempt)
    raise SystemExit(f"flush_cache (sglang /flush_cache) failed: {r.status} {body[:200]!r}")


def measure_seed(model: str, prompts: list[str], max_tokens: int) -> dict:
    """Identical client shape to engine_bench.measure_seed: one streaming
    /v1/completions per prompt, TTFT = first SSE chunk, total = stream end."""
    ttft_s, total_s, tokens_out = [], [], 0
    for prompt in prompts:
        body = json.dumps(
            {"model": model, "prompt": prompt, "max_tokens": max_tokens, "stream": True}
        )
        t0 = time.monotonic()
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        first = None
        text_len = 0
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            if first is None:
                first = time.monotonic()
            text_len += chunk.count(b'"text"')  # rough token proxy per SSE event
        conn.close()
        end = time.monotonic()
        ttft_s.append(first - t0)
        total_s.append(end - t0)
        tokens_out += max(1, text_len)
    return {"ttft_s": ttft_s, "total_s": total_s, "tokens_out": tokens_out}


def build_flags(spec: dict, lc: dict) -> list[str]:
    """launch_config.yaml -> sglang argv (the translation engine_bench.py
    hardcodes for vLLM on its side). `none` sentinels omit the flag."""
    argv = []
    for k, v in spec.get("base_flags", {}).items():
        argv += [k, str(v)]
    if lc.get("speculative_algorithm", "none") != "none":
        argv += [
            "--speculative-algorithm",
            str(lc["speculative_algorithm"]),
            "--speculative-num-steps",
            str(lc.get("speculative_num_steps", 2)),
        ]
    argv += ["--schedule-policy", str(lc.get("schedule_policy", "fcfs"))]
    argv += ["--chunked-prefill-size", str(lc.get("chunked_prefill_size", 8192))]
    argv += ["--max-running-requests", str(lc.get("max_running_requests", 32))]
    return argv


def spawn_engine(model: str, flags: list[str]) -> subprocess.Popen:
    argv = [sys.executable, "-m", "sglang.launch_server", "--model", model] + flags
    env = dict(os.environ)
    log = open("/tmp/engine.log", "ab")  # noqa: SIM115 - lives with the engine proc
    return subprocess.Popen(argv, env=env, stdout=log, stderr=log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import yaml

    tdir = Path(args.task_dir)
    spec = yaml.safe_load((tdir / "task.yaml").read_text())
    model = spec["model"]
    seeds = spec.get("seeds", [101, 202])
    wl = spec.get("workload", {})
    rows = [
        json.loads(line) for line in (tdir / spec["workload_file"]).read_text().splitlines() if line
    ]
    prompts = [r["prompt"] for r in rows]
    lc = yaml.safe_load((tdir / "launch_config.yaml").read_text())
    flags = build_flags(spec, lc)

    print(json.dumps({"event": "boot", "flags": flags}), flush=True)
    proc = spawn_engine(model, flags)
    try:
        wait_healthy()
        flush_cache()  # one flush after health so the first seed starts cold
        tracker = FlushTracker()

        def prepare(seed: int) -> None:
            flush_cache()  # protocol: flush immediately before EVERY seed run
            tracker.mark("default", seed)

        t0 = time.monotonic()
        r = bench_config(
            "default",
            seeds,
            lambda seed: measure_seed(model, prompts, wl.get("max_tokens", 48)),
            tracker,
            prepare=prepare,
        )
        wall_s = time.monotonic() - t0
        n_req = len(prompts) * len(seeds)
        result = {
            "task_id": "sglang_sched_pilot",
            "mode": "client-shim-smoke",
            "launch_config": lc,
            "flags": flags,
            "timing": {
                "p50_ms": r["tpot_ms"]["p50"],
                "p95_ms": r["tpot_ms"]["p95"],
                "p99_ms": r["tpot_ms"]["p99"],
                "ttft_p50_ms": r["ttft_ms"]["p50"],
                "throughput_tok_s": r["throughput_tok_s"],
                "requests_per_s": round(n_req / wall_s, 4),
                "wall_s": round(wall_s, 3),
                "repeats": n_req,
            },
            "seeds": seeds,
            "cross_seed_std": r["cross_seed_std"],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(json.dumps({"event": "done", **result["timing"]}), flush=True)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
