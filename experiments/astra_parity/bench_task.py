#!/usr/bin/env python3
"""In-container bench runner for the Astra parity harness (P4, stage 3).

Runs INSIDE the ar-engine:sglang container (mounted at /parity or beside
it), one task at a time:

    python3 bench_task.py --task-dir /parity/merge_state

Protocol mirrors how Astra measured (arXiv:2509.07506v2 Section 4 and the
repo test scripts of Anjiang-Wei/Astra): per input shape, 100 timed
repetitions after 20 warm-up runs, each repetition bracketed by its own
pair of CUDA events with a synchronize, stats = mean/std/min/max; per-shape
speedup = reference_mean / candidate_mean; the aggregate is the geometric
mean over shapes (paper Section 3.1). Correctness is checked BEFORE any
timing counts (Table 2 reports speedups only for correctness-passing
kernels). Reference = the stock sgl_kernel op; candidate = the clean-room
Astra-technique kernel in the task dir.

Stage-3 gated: the orchestrator dispatches this only when the GPU class
on spark-1 is free (program P4, continuation ladder).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

import torch
import yaml

BF16_ATOL = 1e-2  # Astra's bf16 tolerance (rtol 2e-2, atol 1e-2); fp16 uses task.yaml
BF16_RTOL = 2e-2


def preflight() -> dict:
    info = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nvcc": shutil.which("nvcc"),
        "ninja": shutil.which("ninja"),
    }
    try:
        import sgl_kernel

        info["sgl_kernel"] = getattr(sgl_kernel, "__version__", "present")
    except Exception as exc:  # noqa: BLE001
        info["sgl_kernel"] = f"IMPORT FAILED: {exc}"
    if not torch.cuda.is_available():
        sys.exit("FATAL: CUDA unavailable — this runner belongs on spark-1")
    if info["nvcc"] is None:
        sys.exit("FATAL: nvcc not on PATH — candidate JIT build impossible")
    if info["ninja"] is None:
        sys.exit("FATAL: ninja not on PATH — torch cpp_extension.load needs it")
    return info


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_inputs(task: dict, shape, dtype: torch.dtype, seed: int):
    """Seeded per-shape inputs; layout follows Astra's test scripts."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    name = task["kernel_sgl_name"]
    if name == "merge_state":
        s, h, d = shape
        v_a = torch.randn((s, h, d), generator=gen, device="cuda", dtype=torch.float32)
        v_b = torch.randn((s, h, d), generator=gen, device="cuda", dtype=torch.float32)
        s_a = torch.randn((s, h), generator=gen, device="cuda", dtype=torch.float32)
        s_b = torch.randn((s, h), generator=gen, device="cuda", dtype=torch.float32)
        return (v_a.to(dtype), s_a, v_b.to(dtype), s_b)
    if name == "fused_add_rmsnorm":
        b, hidden = shape
        x = torch.randn((b, hidden), generator=gen, device="cuda", dtype=torch.float32)
        r = torch.randn((b, hidden), generator=gen, device="cuda", dtype=torch.float32)
        w = torch.randn((hidden,), generator=gen, device="cuda", dtype=torch.float32)
        return (x, r, w, task.get("eps", 1e-5))
    if name == "silu_and_mul":
        b, d = shape
        x_full = torch.randn((b, 2 * d), generator=gen, device="cuda", dtype=torch.float32)
        return (x_full.to(dtype),)
    raise ValueError(f"unknown kernel task {name}")


def clone_args(args):
    return tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)


def correctness(task: dict, ref, cand, args) -> dict:
    """Candidate vs stock reference on fresh clones; fp32 upcast compare."""
    ref_args, cand_args = clone_args(args), clone_args(args)
    ref_out = ref(*ref_args)
    cand_out = cand(*cand_args)
    name = task["kernel_sgl_name"]
    is_bf16 = any(isinstance(a, torch.Tensor) and a.dtype == torch.bfloat16 for a in args)
    atol = BF16_ATOL if is_bf16 else float(task["atol"])
    rtol = BF16_RTOL if is_bf16 else float(task["rtol"])

    def close(a, b, at, rt):
        af, bf = a.float(), b.float()
        ok = torch.allclose(bf, af, rtol=rt, atol=at)
        max_abs = (bf - af).abs().max().item() if bf.numel() else 0.0
        return ok, max_abs

    if name == "merge_state":  # two outputs: values + fp32 LSE scores
        ok_v, dv = close(ref_out[0], cand_out[0], atol, rtol)
        ok_s, ds = close(ref_out[1], cand_out[1], task["score_atol"], task["score_rtol"])
        return {"ok": bool(ok_v and ok_s), "max_abs_values": dv, "max_abs_scores": ds}
    # fused_add_rmsnorm (compares `input` only — see README semantic delta)
    # and silu_and_mul have a single output tensor.
    ok, dv = close(ref_out, cand_out, atol, rtol)
    return {"ok": bool(ok), "max_abs": dv}


def time_fn(fn, args, warmup: int, iters: int, refresh_in_place: bool, method: str = "cuda_events"):
    """Astra's timing: per-iteration CUDA events, sync each time.

    method="do_bench" instead runs the repo's AD3 fair-timing call
    (harness/kernel_bench.py: triton do_bench, warmup/rep in ms, L2 flush
    between reps by do_bench's default zero-buffer write) — the
    orchestrator's stage-3 protocol option.
    """
    if method == "do_bench":
        from triton.testing import do_bench  # in the engine/candidate images

        if refresh_in_place:
            # do_bench re-invokes the callable many times; feed it a fresh
            # clone each call so in-place kernels see clean state.
            def call():
                fn(*clone_args(args))

        else:
            call = lambda: fn(*args)

        ms = do_bench(call, warmup=25, rep=100)
        return {"mean_ms": ms, "std_ms": None, "min_ms": None, "max_ms": None, "method": "do_bench"}
    for _ in range(warmup):
        call_args = clone_args(args) if refresh_in_place else args
        fn(*call_args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        call_args = clone_args(args) if refresh_in_place else args
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*call_args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {
        "mean_ms": statistics.fmean(times),
        "std_ms": statistics.pstdev(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "method": "cuda_events",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True, type=Path)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--dtypes", nargs="*", default=None, help="subset of task dtypes, e.g. fp16")
    ap.add_argument(
        "--method",
        choices=("cuda_events", "do_bench"),
        default="cuda_events",
        help="cuda_events = Astra's protocol (parity-comparable);"
        " do_bench = AD3 fair timing (harness/kernel_bench.py)",
    )
    args = ap.parse_args()

    task = yaml.safe_load((args.task_dir / "task.yaml").read_text())
    timing = task.get("timing", {})
    warmup = args.warmup if args.warmup is not None else timing.get("warmup", 20)
    iters = args.iters if args.iters is not None else timing.get("iters", 100)

    info = preflight()
    ref = load_module(args.task_dir / task["reference_entry"], "astra_ref").get_reference()
    cand = load_module(args.task_dir / task["entry"], "astra_cand").get_candidate()

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    wanted = args.dtypes or task["dtypes"]
    in_place = task["kernel_sgl_name"] == "fused_add_rmsnorm"
    per_shape_reported = {
        tuple(p["shape"]): p["speedup"] for p in task.get("astra_reported", {}).get("per_shape", [])
    }

    records = []
    print(json.dumps({"event": "preflight", **info}))
    for dtype_name in wanted:
        dtype = dtype_map[dtype_name]
        speedups = []
        for i, shape in enumerate(task["shapes"]):
            inputs = make_inputs(task, shape, dtype, seed=1000 + i)
            corr = correctness(task, ref, cand, inputs)
            rec = {
                "event": "shape",
                "task": task["kernel_sgl_name"],
                "dtype": dtype_name,
                "shape": list(shape),
                "correct": corr["ok"],
            }
            if not corr["ok"]:
                rec.update(corr)
                records.append(rec)
                print(json.dumps(rec))
                continue  # no timing counts for a failing shape
            rec["correctness_detail"] = corr
            ref_t = time_fn(
                ref, inputs, warmup, iters, refresh_in_place=in_place, method=args.method
            )
            cand_t = time_fn(
                cand, inputs, warmup, iters, refresh_in_place=in_place, method=args.method
            )
            speedup = ref_t["mean_ms"] / cand_t["mean_ms"]
            rec.update({"ref": ref_t, "cand": cand_t, "speedup": speedup})
            if tuple(shape) in per_shape_reported:
                rec["astra_shape_speedup"] = per_shape_reported[tuple(shape)]
                rec["shape_parity_ratio"] = speedup / per_shape_reported[tuple(shape)]
            speedups.append(speedup)
            records.append(rec)
            print(json.dumps(rec))
        if speedups:
            geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
            reported = task["astra_reported"]["table2_speedup"]
            summary = {
                "event": "summary",
                "task": task["kernel_sgl_name"],
                "dtype": dtype_name,
                "n_shapes": len(speedups),
                "geomean_speedup": geo,
                "astra_table2_speedup": reported,
                "parity_ratio": geo / reported,
                "within_10pct": abs(geo / reported - 1.0) <= 0.10,
            }
            records.append(summary)
            print(json.dumps(summary))
    Path("parity_records.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
