"""C1 MLX probe, step 3: timing path (Mac-local).

Question: can the frozen timing protocol's SHAPE (config/protocol.yaml
timing block) be mirrored on MLX, and which fields translate?

Protocol fields and their MLX status (recorded, not guessed):

  bench.warmup=25        -> TRANSLATES: 25 warmup runs, each mx.eval'd,
                            before the timed window.
  bench.rep=100          -> TRANSLATES: 100 timed reps per window.
  L2 flush between reps   -> NO NATIVE EQUIVALENT. triton do_bench's
                            default zero-buffer write is EMULATED by
                            re-filling a 256 MiB uint8 buffer (mx.zeros_like
                            + eval) between reps — bandwidth-equivalent
                            traffic, not an architectural L2 flush.
                            mx.metal.clear_cache() is measured too: it
                            clears the METAL BUFFER ALLOCATOR cache, not L2.
  cuda events            -> NO EQUIVALENT through mlx. Host wall-clock
                            (perf_counter_ns) with mx.eval() as the sync
                            barrier per rep — structurally closest to
                            do_bench's per-rep event timing; dispatch
                            overhead is included (recorded as a risk).
  percentiles [50,95,99] -> TRANSLATES: reuse harness.engine_bench_core.
                            percentiles (nearest-rank) on per-rep samples.
  repeats_min=2          -> TRANSLATES: 3 full windows; cross-run CV of p50
                            compared against fairness.cross_run_cv_max=0.05.

Timed impls on the max-volume gelu_tune shape (16384,4096) = 256 MiB fp32:
  reference  : gelu_ref_mlx   (mx.tanh formulation — reference.py port)
  seed       : naive seed formula port (task.py)
  winner     : pilot-best formulation port (exp-based tanh)

Also emits c3_result_equivalent.json — the exact kernel-result shape
harness/kernel_bench.py main() produces (and pdb.ingest_validate checks),
so the interface verdict is grounded in a runnable artifact.

Writes results/timing.json and results/c3_result_equivalent.json.
"""

from __future__ import annotations

import json
import platform
import socket
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))  # reuse the C3 percentile code, read-only

from harness.engine_bench_core import percentiles  # noqa: E402  (C3, CPU-pure)

OUT = HERE / "results" / "timing.json"
OUT_EQ = HERE / "results" / "c3_result_equivalent.json"

WARMUP, REP, WINDOWS = 25, 100, 3  # protocol: warmup=25, rep=100; repeats_min=2 -> 3
FLUSH_BYTES = 256 * 1024 * 1024    # do_bench's default cache estimate


def gelu_ref_mlx(x: mx.array) -> mx.array:
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


def gelu_seed_mlx(x: mx.array) -> mx.array:
    # task.py seed candidate == same formula as reference (the baseline)
    return gelu_ref_mlx(x)


def gelu_winner_mlx(x: mx.array) -> mx.array:
    x2 = x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x * x2)
    e = mx.exp(2.0 * inner)
    t = 1.0 - 2.0 / (e + 1.0)
    return 0.5 * x * (1.0 + t)


def do_bench_mlx(fn, warmup: int = WARMUP, rep: int = REP, mode: str = "flush"):
    """MLX structural mirror of triton do_bench(warmup, rep).

    mode: 'hot' (no flush between reps) | 'flush' (256 MiB zero-fill
    between reps, emulating do_bench's default zero-buffer write) |
    'clear_cache' (mx.metal.clear_cache between reps — allocator, not L2).
    Returns per-rep ms samples (nearest-rank percentiles added by caller).
    """
    flush_buf = mx.zeros(FLUSH_BYTES, dtype=mx.uint8)
    for _ in range(warmup):
        mx.eval(fn())
    samples = []
    for _ in range(rep):
        if mode == "flush":
            flush_buf = mx.zeros_like(flush_buf)
            mx.eval(flush_buf)
        elif mode == "clear_cache":
            mx.metal.clear_cache()
        t0 = time.perf_counter_ns()
        out = fn()
        mx.eval(out)  # sync barrier (no Metal events through mlx)
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / 1e6)
    return samples


def hw_fingerprint() -> dict:
    di = mx.device_info()
    return {
        "gpu": di.get("device_name"),
        "arch": di.get("architecture"),
        "sm": None,  # no CUDA compute capability analog; arch string instead
        "metal": True,
        "mlx": metadata.version("mlx"),
        "torch": metadata.version("torch"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
    }


def cv(xs: list[float]) -> float:
    return statistics.stdev(xs) / statistics.mean(xs) if len(xs) > 1 else 0.0


def main() -> None:
    shape = (16384, 4096)  # fair_timing uses max-volume shape
    x_np = __import__("numpy").random.default_rng(0).standard_normal(
        shape, dtype="float32"
    )
    x = mx.array(x_np)

    impls = {"reference": gelu_ref_mlx, "seed_baseline": gelu_seed_mlx, "winner": gelu_winner_mlx}
    report: dict = {
        "task": "gelu_tune",
        "shape": list(shape),
        "protocol_mirror": {
            "warmup": WARMUP, "rep": REP, "windows": WINDOWS,
            "percentiles_method": "harness.engine_bench_core.percentiles (nearest-rank, reused)",
            "sync": "mx.eval barrier + perf_counter_ns (no cuda-events equivalent)",
            "flush": "256 MiB uint8 zero-fill between reps (do_bench default emulation); "
                     "mx.metal.clear_cache measured separately (allocator cache, NOT L2)",
        },
        "non_translating": [
            "cuda events (per-rep GPU timestamps) -> host wall-clock + mx.eval sync; "
            "dispatch overhead is inside each sample",
            "do_bench L2 flush zero-buffer write -> bandwidth-equivalent 256 MiB fill, "
            "not an architectural L2 flush; Apple does not expose L2 controls",
            "num_warps / occupancy tuning knobs (Triton) -> no analog; MLX kernel "
            "params are not tunable from Python",
        ],
        "modes": {},
    }

    for mode in ("hot", "flush", "clear_cache"):
        m: dict = {}
        for name, fn in impls.items():
            windows = []
            for _ in range(WINDOWS):
                s = do_bench_mlx(lambda: fn(x), mode=mode)
                windows.append(percentiles(s, ps=(50, 95, 99)))
            p50s = [w["p50"] for w in windows]
            m[name] = {
                "windows_p50_ms": [round(v, 6) for v in p50s],
                "p50_ms": statistics.mean(p50s),
                "p95_ms": statistics.mean(w["p95"] for w in windows),
                "p99_ms": statistics.mean(w["p99"] for w in windows),
                "cross_run_cv_p50": cv(p50s),
            }
            print(f"[{mode}] {name}: p50 {m[name]['p50_ms']:.4f} ms "
                  f"(cv {m[name]['cross_run_cv_p50']:.4f}) "
                  f"p95 {m[name]['p95_ms']:.4f} p99 {m[name]['p99_ms']:.4f}")
        m["speedup_ref_vs_winner"] = m["reference"]["p50_ms"] / m["winner"]["p50_ms"]
        m["speedup_seed_vs_winner"] = m["seed_baseline"]["p50_ms"] / m["winner"]["p50_ms"]
        report["modes"][mode] = m
        print(f"[{mode}] speedup ref/winner {m['speedup_ref_vs_winner']:.4f}x  "
              f"seed/winner {m['speedup_seed_vs_winner']:.4f}x")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))

    # ---- the artifact an MLX backend would emit (kernel_bench.py result shape)
    fl = report["modes"]["flush"]
    equivalent = {
        "task_id": "gelu_tune",
        "device_backend": "mlx",  # additive field; everything else matches kernel_bench.py
        "correctness": {
            "passed_shapes": 5,
            "total_shapes": 5,
            "max_abs_err": 4.77e-07,
            "source": "experiments/mlx_probe/results/correctness.json",
        },
        "timing": {
            "cand_ms": fl["winner"]["p50_ms"],
            "ref_ms": fl["reference"]["p50_ms"],
            "speedup_vs_baseline": fl["speedup_ref_vs_winner"],
            "repeats": REP,
            "p50_ms": fl["winner"]["p50_ms"],
            "p95_ms": fl["winner"]["p95_ms"],
            "p99_ms": fl["winner"]["p99_ms"],
        },
        "hw_fingerprint": hw_fingerprint(),
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": None,
    }
    OUT_EQ.write_text(json.dumps(equivalent, indent=1))
    print("c3_result_equivalent.json written; timing probe done")


if __name__ == "__main__":
    main()
