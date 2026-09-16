"""MLX kernel backend (Phase 6 Track C, C2a chunk 1) — the Mac-local
held-out device path (owner decision D6-9-A; config/protocol.yaml devices
comment; observability/protocol-notes.md "Held-out device sanctioned",
2026-09-16).

Productionizes the C1 probe (experiments/mlx_probe/ — the prototype; this
module is its production path, the probe dir stays untouched as reference).
Implements the C3 kernel-harness interface points the probe verified:

  - check_correctness: multi-shape randn inputs, mx.allclose at the task's
    recorded atol/rtol (semantics == torch.allclose: |a-b| <= atol +
    rtol*|b|, probe-verified at the boundary), mx.abs().max() for
    max_abs_err.
  - fair_timing: structural mirror of triton do_bench(warmup=25, rep=100):
    warmup runs each mx.eval'd before the timed window; per-rep host
    perf_counter_ns across an mx.eval sync barrier (no cuda-events analog
    — dispatch overhead is inside each sample, fine at ms scale); do_bench's
    default L2 flush is EMULATED by a 256 MiB uint8 zero-fill between reps
    (probe-measured <=0.3% p50 delta on streaming tasks; mx.clear_cache is
    an allocator clear, NOT L2 — destabilizing, never used for flushing).
    Percentile extraction is harness.engine_bench_core.percentiles, reused
    unmodified (frozen protocol p-set 50/95/99, nearest-rank). Divergence
    from kernel_bench.py, disclosed: that path records do_bench's mean as
    p50_ms; this path records the true nearest-rank p50 of per-rep samples
    (C1 results/c3_result_equivalent.json precedent — same artifact shape).
  - hw_fingerprint: mx.device_info() identity; sm is None (no CUDA
    compute-capability analog), the Apple arch string is additive.
  - resolve_task_dir / load_module: device-agnostic — reused as-is from
    harness/kernel_bench.py.

Input surface — the ALGORITHM-LEVEL PORT (binding, D6-9-A): candidates are
mx-op ports of a committed variant's algorithm, authored per retest as a
port module defining callables ``reference(x)`` and ``candidate(x)``
(plus optional ``baseline(x)``, selected with --impl baseline for the
per-device baseline re-derivation). No Triton kernel ever executes here —
there is no Triton on Metal; the committed artifact is NOT what runs.

Result JSON: the exact harness/kernel_bench.py main() contract
{task_id, correctness, timing, hw_fingerprint, flags, seeds} plus additive
"device_backend": "mlx", timing p95/p99, and an "mlx" protocol-transparency
block. Accepted by pdb.ingest_validate.validate_result(kind="kernel")
(C1 §3; tested in pdb/tests and here).

Scope (BINDING): kernel tasks only; per-device baseline re-derivation —
ratios never compared across devices as absolutes; no NCU/ASI analog on
this path (G5 needs neither).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import mlx.core as mx

# runnable both as a module (orchestrator dispatch) and as a script
# (python harness/kernel_bench_mlx.py ...) — the probe's convention
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from harness.engine_bench_core import percentiles
from harness.kernel_bench import load_module, resolve_task_dir

WARMUP = 25  # config/protocol.yaml timing.bench.warmup
REP = 100  # config/protocol.yaml timing.bench.rep
FLUSH_BYTES = 256 * 1024 * 1024  # triton do_bench's default cache estimate


def hw_fingerprint() -> dict:
    """MLX device identity (kernel_bench.hw_fingerprint analog; sm has no
    analog on Metal — the Apple architecture string carries it instead)."""
    di = mx.device_info()
    return {
        "gpu": di.get("device_name"),
        "sm": None,
        "hostname": platform.node(),
        # additive, MLX-specific:
        "arch": di.get("architecture"),
        "metal": True,
        "mlx": metadata.version("mlx"),
    }


def randn(shape: tuple[int, ...], seed: int = 0) -> mx.array:
    """Deterministic fp32 standard-normal input (the C1 probe used
    torch.manual_seed(0); here mx.random is the self-contained source —
    determinism is an audit feature, not a protocol change)."""
    mx.random.seed(seed)
    return mx.random.normal(shape, dtype=mx.float32)


def check_correctness(
    candidate, reference, shapes, atol: float, rtol: float, seed: int = 0
) -> dict:
    passed, worst = 0, 0.0
    for i, shape in enumerate(shapes):
        x = randn(shape, seed=seed + i)
        got, want = candidate(x), reference(x)
        mx.eval(got, want)
        err = float(mx.abs(got - want).max().item())
        worst = max(worst, err)
        passed += int(mx.allclose(got, want, atol=atol, rtol=rtol))
    return {"passed_shapes": passed, "total_shapes": len(shapes), "max_abs_err": worst}


def do_bench_mlx(fn, warmup: int = WARMUP, rep: int = REP, mode: str = "flush") -> list[float]:
    """Per-rep ms samples — the structural do_bench mirror (C1
    timing_probe.py). mode: 'flush' (256 MiB zero-fill between reps,
    emulating do_bench's default zero-buffer write), 'hot' (no flush),
    'clear_cache' (allocator clear — kept only to reproduce the probe's
    destabilization measurement; never the default)."""
    if mode not in ("flush", "hot", "clear_cache"):
        raise ValueError(f"unknown bench mode {mode!r}")
    flush_buf = mx.zeros(FLUSH_BYTES, dtype=mx.uint8)
    for _ in range(warmup):
        mx.eval(fn())
    samples = []
    for _ in range(rep):
        if mode == "flush":
            flush_buf = mx.zeros_like(flush_buf)
            mx.eval(flush_buf)
        elif mode == "clear_cache":
            mx.clear_cache()
        t0 = time.perf_counter_ns()
        out = fn()
        mx.eval(out)  # sync barrier — no Metal events through mlx
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    return samples


def fair_timing(
    candidate,
    reference,
    shape,
    warmup: int = WARMUP,
    rep: int = REP,
    mode: str = "flush",
    seed: int = 0,
) -> dict:
    x = randn(shape, seed=seed)
    cand_p = percentiles(do_bench_mlx(lambda: candidate(x), warmup, rep, mode))
    ref_p = percentiles(do_bench_mlx(lambda: reference(x), warmup, rep, mode))
    return {
        "cand_ms": cand_p["p50"],
        "ref_ms": ref_p["p50"],
        "speedup_vs_baseline": ref_p["p50"] / cand_p["p50"],
        "repeats": rep,
        "p50_ms": cand_p["p50"],
        # additive percentiles (frozen p-set from engine_bench_core):
        "p95_ms": cand_p["p95"],
        "p99_ms": cand_p["p99"],
    }


def load_port(path: Path):
    """Load an algorithm-level port module: must expose callable
    ``reference(x)`` and ``candidate(x)``; ``baseline(x)`` is optional
    (needed only for --impl baseline, the per-device re-derivation run)."""
    mod = load_module(path)
    for attr in ("reference", "candidate"):
        if not callable(getattr(mod, attr, None)):
            raise SystemExit(f"port {path}: missing callable {attr}(x)")
    return mod


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument(
        "--port",
        required=True,
        help="algorithm-level mx port module (reference+candidate[+baseline] callables)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--impl",
        default="candidate",
        choices=("candidate", "baseline"),
        help="which port callable to measure (baseline = per-device re-derivation run)",
    )
    ap.add_argument("--mode", default="flush", choices=("flush", "hot", "clear_cache"))
    ap.add_argument(
        "--warmup", type=int, default=WARMUP, help=f"warmup runs (default {WARMUP}; tests override)"
    )
    ap.add_argument(
        "--rep", type=int, default=REP, help=f"timed reps (default {REP}; tests override)"
    )
    args = ap.parse_args(argv)

    import yaml

    tdir = resolve_task_dir(args.task)
    cfg = yaml.safe_load((tdir / "task.yaml").read_text())
    port = load_port(Path(args.port))
    impl = getattr(port, args.impl)
    if not callable(impl):
        raise SystemExit(f"port {args.port}: --impl {args.impl} needs a callable {args.impl}(x)")

    shapes = [tuple(s) for s in cfg["shapes"]]
    correctness = check_correctness(
        impl, port.reference, shapes, cfg["atol"], cfg["rtol"]
    )
    timing = None
    if correctness["passed_shapes"] == correctness["total_shapes"]:
        timing = fair_timing(
            impl,
            port.reference,
            max(shapes, key=lambda s: math.prod(s)),
            warmup=args.warmup,
            rep=args.rep,
            mode=args.mode,
        )

    result = {
        "task_id": args.task,
        # additive marker; every frozen key below matches kernel_bench.py:
        "device_backend": "mlx",
        "correctness": correctness,
        "timing": timing,
        "hw_fingerprint": hw_fingerprint(),
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": None,  # kernel tasks report no paired seeds
        "mlx": {  # protocol transparency (non-translating fields, recorded)
            "port": str(args.port),
            "impl": args.impl,
            "mode": args.mode,
            "warmup": args.warmup,
            "rep": args.rep,
            "flush_bytes": FLUSH_BYTES if args.mode == "flush" else 0,
            "sync": "mx.eval barrier + perf_counter_ns (no cuda-events analog)",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
