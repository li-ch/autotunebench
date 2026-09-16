"""One-shot engine-log capture for Task 4.2c validation (2026-09-14).

Runs INSIDE the pinned ar-engine:vllm container (same docker shape as
orchestrator.executor.build_run_command) and reuses harness.engine_bench's
own spawn/measure/probe functions, so the captured scheduler log is
representative of real pilot runs. Two boots:

  phase A — pilot flags + spec-decode ON (ngram/4, max-num-seqs 32):
    8-thread concurrent burst (queue/waiting lines), a sequential
    measure_seed pass (steady-state KV lines), probe_acceptance (the
    endpoint value the M1 review flagged as unvalidated).
  phase B — tiny KV pool (util 0.22, max-num-seqs 64), 16 concurrent
    512-token requests: best-effort preemption-line trigger.

Outputs /workspace/out/{engine_a.log, engine_b.log, capture.json}.
"""

from __future__ import annotations

import http.client
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/workspace")

from harness.engine_bench import (
    PORT,
    measure_seed,
    probe_acceptance,
    spawn_engine,
    wait_healthy,
)
from harness.engine_bench_core import gen_workload

MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUT = Path("/workspace/out")


def burst(n: int, max_tokens: int, prompt_pad: int = 20) -> list[str]:
    """n concurrent streaming completions — forces Running>1/Waiting>0."""
    errs: list[str] = []

    def one() -> None:
        try:
            body = json.dumps(
                {
                    "model": MODEL,
                    "prompt": "Write a long story about a robot."
                    + " with vivid detail" * prompt_pad,
                    "max_tokens": max_tokens,
                    "stream": True,
                }
            )
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
            conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            while resp.read1(65536):
                pass
            conn.close()
        except Exception as exc:  # noqa: BLE001 - capture tool, log and move on
            errs.append(repr(exc))

    threads = [threading.Thread(target=one) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errs


def run_phase(name: str, flags: dict[str, str], phase, health_s: int) -> dict:
    t0 = time.monotonic()
    proc = spawn_engine(MODEL, flags)
    result = {"phase": name, "flags": flags, "errors": []}
    try:
        wait_healthy(timeout_s=health_s)
        result.update(phase())
    except BaseException as exc:  # noqa: BLE001
        result["errors"].append(repr(exc))
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    result["wall_s"] = round(time.monotonic() - t0, 1)
    dst = OUT / f"engine_{name}.log"
    src = Path("/tmp/engine.log")
    if src.exists():
        shutil.move(str(src), str(dst))
        result["log_bytes"] = dst.stat().st_size
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    def phase_a() -> dict:
        errs = burst(8, 128)
        seq = measure_seed(MODEL, gen_workload(101, 4, 256), 48)
        acc = probe_acceptance(MODEL)
        return {"burst_errors": errs, "seq_tokens_out": seq["tokens_out"], "acceptance_probe": acc}

    def phase_b() -> dict:
        return {"burst_errors": burst(16, 512, prompt_pad=60)}

    a = run_phase(
        "a",
        {
            "--max-model-len": "4096",
            "--gpu-memory-utilization": "0.85",
            "--spec-method": "ngram",
            "--spec-tokens": "4",
            "--max-num-seqs": "32",
        },
        phase_a,
        health_s=420,
    )
    time.sleep(10)  # let the GPU settle between boots
    b = run_phase(
        "b",
        {"--max-model-len": "4096", "--gpu-memory-utilization": "0.30", "--max-num-seqs": "64"},
        phase_b,
        health_s=240,
    )

    (OUT / "capture.json").write_text(json.dumps({"a": a, "b": b}, indent=1))
    print(
        json.dumps(
            {
                "a": {k: a[k] for k in ("wall_s", "log_bytes", "acceptance_probe")},
                "b": {k: b[k] for k in ("wall_s", "log_bytes")},
            }
        )
    )


if __name__ == "__main__":
    main()
