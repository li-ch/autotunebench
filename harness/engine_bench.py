"""C3 engine harness CLI: boot engine per launch config on loopback, run the
flush-cache + paired-seed protocol, write BenchMeasurement JSON.

Runs inside the candidate container (image ar-engine:vllm or ar-engine:sglang)
driven by the C2 runner — the engine is spawned as a subprocess on 127.0.0.1,
which works under --network=none since server and client share the namespace.

    python harness/engine_bench.py --task <id> --out /workspace/out/result.json

B3 (2026-09-15): per-task engine backend selected by task.yaml's `engine:`
field — the same field orchestrator.cli._resolve_engine_image reads for the
image pin, so image and backend cannot disagree. Default 'vllm' is
regression-pinned byte-identical (spawn argv, flush route, flag translation);
'sglang' spawns sglang.launch_server, flushes via /flush_cache, and uses the
flag vocabulary the B2 client shim proved against the pinned image.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.engine_bench_core import (
    FlushTracker,
    bench_config,
    gen_workload,
)
from harness.kernel_bench import hw_fingerprint

PORT = 8299

# Per-engine server facts (B3). vLLM v0.29 flushes via POST /reset_prefix_cache
# (JSON {"success": true}); sglang v0.5.19 keeps POST /flush_cache (plain-text
# body, 200 == flushed — verified at the pin in sglang/srt/entrypoints/
# http_server.py L980-995 of image sha256:4183465428fb).
FLUSH_ROUTES = {"vllm": "/reset_prefix_cache", "sglang": "/flush_cache"}


def select_engine(spec: dict) -> str:
    """task.yaml `engine:` -> harness backend. Default 'vllm' so the
    spec_decode_pilot corpus keeps running byte-identically; unknown engines
    fail fast (mirrors orchestrator.cli._resolve_engine_image, which resolves
    the image side of the same field)."""
    engine = spec.get("engine", "vllm")
    if engine not in FLUSH_ROUTES:
        known = ", ".join(sorted(FLUSH_ROUTES))
        raise SystemExit(
            f"engine_bench: unknown engine {engine!r} in task.yaml (supported: {known})"
        )
    return engine


def wait_healthy(timeout_s: int = 900) -> None:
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
    raise SystemExit(f"engine never became healthy; engine log tail:\n{tail}")


def _flush_ok(engine: str, status: int, body: bytes) -> bool:
    if status != 200:
        return False
    if engine == "sglang":
        return True  # plain-text body at the pin; 200 == flushed
    return json.loads(body).get("success") is True


def flush_cache(engine: str = "vllm") -> None:
    """Fair-benchmarking cache flush before every seed run. vLLM v0.29
    replaced POST /flush_cache with POST /reset_prefix_cache (same
    semantics; dev-mode gated); sglang keeps /flush_cache. Both can
    transiently fail while blocks are held — retry."""
    route = FLUSH_ROUTES[engine]
    for attempt in range(5):
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
        conn.request("POST", route)
        r = conn.getresponse()
        body = r.read()
        conn.close()
        if _flush_ok(engine, r.status, body):
            return
        time.sleep(2 + 2 * attempt)
    raise SystemExit(f"flush_cache ({route}) failed: {r.status} {body[:200]!r}")


def measure_seed(model: str, prompts: list[str], max_tokens: int) -> dict:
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


def probe_acceptance(model: str) -> float | None:
    """Dense spec-decode feedback: one non-stream probe, read the response's
    spec-decode metrics (v0.29 surfaces draft acceptance there)."""
    body = json.dumps(
        {"model": model, "prompt": "Explain caching in one sentence.", "max_tokens": 32}
    )
    try:
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        resp = json.loads(conn.getresponse().read())
        conn.close()
    except (OSError, ValueError):
        return None
    m = resp.get("metrics") or {}
    for key in ("draft_acceptance_rate", "acceptance_rate", "spec_decode", "draft_acceptance"):
        if isinstance(m, dict) and key in m:
            v = m[key]
            return float(v) if isinstance(v, (int, float)) else None
    return None


def spawn_engine(model: str, flags, engine: str = "vllm") -> subprocess.Popen:
    """flags: dict[str, str] for vllm (base_flags + build_flags output),
    list[str] for sglang (build_flags_sglang output, host/port included)."""
    env = dict(os.environ)
    if engine == "sglang":
        argv = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--model",
            model,
        ] + list(flags)
    else:
        argv = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--port",
            str(PORT),
        ]
        for k, v in flags.items():
            argv += [k, v]
        env.setdefault("VLLM_SERVER_DEV_MODE", "1")  # /flush_cache endpoint; bench only
        env.setdefault("HF_HUB_DISABLE_XET", "1")
    log = open("/tmp/engine.log", "ab")  # noqa: SIM115 - lives with the engine proc
    return subprocess.Popen(argv, env=env, stdout=log, stderr=log)


def build_flags(spec: dict, lc: dict) -> dict[str, str]:
    """vLLM: task base_flags + launch_config.yaml -> engine flag dict.
    Regression-pinned: byte-identical to the pre-B3 inline translation
    (dict insertion order == argv order)."""
    flags = dict(spec.get("base_flags", {}))
    flags["--max-num-seqs"] = str(lc.get("max_num_seqs", 32))
    if lc.get("spec_method", "none") != "none":
        flags["--spec-method"] = str(lc["spec_method"])
        flags["--spec-tokens"] = str(lc.get("spec_tokens", 4))
        if lc["spec_method"] == "draft_model":
            flags["--spec-model"] = str(spec.get("draft_model"))
    return flags


def build_flags_sglang(spec: dict, lc: dict) -> list[str]:
    """sglang: task base_flags (host/port included) + launch_config.yaml ->
    engine argv list. The translation the B2 client shim proved live against
    the pinned image (experiments/sglang_sched_pilot/client_shim.py
    build_flags); `none` sentinels omit the speculative flags."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import yaml

    tdir = (
        Path("/workspace")
        if (Path("/workspace") / "task.yaml").exists()
        else (
            Path("/workspace/experiments") / args.task
            if (Path("/workspace/experiments") / args.task / "task.yaml").exists()
            else Path(__file__).resolve().parents[1] / "experiments" / args.task
        )
    )
    spec = yaml.safe_load((tdir / "task.yaml").read_text())
    engine = select_engine(spec)
    model = spec["model"]
    seeds = spec.get("seeds", [101, 202])
    wl = spec.get("workload", {})

    # workload: explicit file (deterministic, shared visible set) or generated
    if spec.get("workload_file"):
        wf = tdir / spec["workload_file"]
        rows = [json.loads(line) for line in wf.read_text().splitlines() if line]
        prompts_by_seed = {s: [r["prompt"] for r in rows] for s in seeds}
    else:
        prompts_by_seed = {
            s: gen_workload(s, wl.get("requests", 16), wl.get("prompt_tokens", 128)) for s in seeds
        }

    # configs: candidate launch_config.yaml (worktree) wins over task.yaml
    cand_cfg_path = tdir / "launch_config.yaml"
    if cand_cfg_path.exists():
        lc = yaml.safe_load(cand_cfg_path.read_text())
        if engine == "sglang":
            flags = build_flags_sglang(spec, lc)
        else:
            flags = build_flags(spec, lc)
        configs = [{"name": "candidate", "flags": flags, "launch_config": lc}]
    else:
        configs = spec.get("configs", [])

    tracker = FlushTracker()
    results = []
    n_req = sum(len(p) for p in prompts_by_seed.values())
    for cfg in configs:
        flags = cfg["flags"]
        proc = spawn_engine(model, flags, engine)
        try:
            wait_healthy()

            def prepare(seed: int, name: str = cfg["name"]) -> None:
                flush_cache(engine)  # protocol: flush immediately before EVERY seed run
                tracker.mark(name, seed)

            t_bench = time.monotonic()
            r = bench_config(
                cfg["name"],
                seeds,
                lambda seed: measure_seed(model, prompts_by_seed[seed], wl.get("max_tokens", 32)),
                tracker,
                prepare=prepare,
            )
            if engine == "sglang":
                # frozen B2 readout semantics (client shim): requests/s over
                # the bench window, excluding boot/health/flush overhead
                r["requests_per_s"] = round(n_req / max(time.monotonic() - t_bench, 1e-9), 4)
            r["flags"] = flags
            if cfg.get("launch_config"):
                r["launch_config"] = cfg["launch_config"]
            r["acceptance_rate"] = probe_acceptance(model)
            results.append(r)
        finally:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=60)

    base = results[0]
    result = {
        "task_id": args.task,
        "correctness": {
            "passed_shapes": len(results),
            "total_shapes": len(results),
            "max_abs_err": 0.0,
        },
        "timing": {
            "p50_ms": base["tpot_ms"]["p50"],
            "speedup_vs_baseline": (base["tpot_ms"]["p50"] / r["tpot_ms"]["p50"])
            if len(results) > 1
            else 1.0,
            "repeats": sum(wl.get("requests", 16) for _ in seeds),
        },
        "engine": {"configs": results, "seeds": seeds},
        "hw_fingerprint": hw_fingerprint(),
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": seeds,
    }
    if engine == "sglang":
        # frozen B2 readout: primary metric requests/s (verdicts are ratios
        # vs SGLANG_DEFAULT_TPUT, so it must ride the result the DB stores)
        result["timing"]["requests_per_s"] = base["requests_per_s"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
