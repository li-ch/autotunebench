"""KernelBench Level-1 adapter behind the C3 interface (Phase 5, Task 5.1).

Loads reference-chain task files (ScalingIntelligence/KernelBench, MIT;
vendored under experiments/kernelbench_l1/kernelbench_tasks/ with the
upstream LICENSE and commit) and exposes them to our harness:

    load_task(path)  -> {name, model(cuda), inputs(cuda list), init_inputs}
    eager_forward    -> output tensor(s)
    check_output     -> our allclose protocol (atol/rtol from task.yaml)
    time_eager       -> triton do_bench of the eager model (the baseline
                        the >=1.2x acceptance is measured against)

Deviations from the reference chain are findings, not improvements
(sub-plan rule); this adapter adds NO semantics of its own beyond the
AD3 protocol (do_bench, cuda, float32 inputs as generated).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


def load_task(path: str | Path) -> dict:
    spec = importlib.util.spec_from_file_location("kb_task", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    init_inputs = mod.get_init_inputs()
    model = mod.Model(*init_inputs).cuda()
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
    return {
        "name": Path(path).stem,
        "model": model,
        "inputs": inputs,
        "init_inputs": init_inputs,
    }


def eager_forward(task: dict):
    with torch.no_grad():
        return task["model"](*task["inputs"])


def check_output(got, want, atol: float, rtol: float) -> dict:
    """KernelBench-style check under OUR protocol values."""
    if isinstance(got, tuple):
        got = got[0]
    if isinstance(want, tuple):
        want = want[0]
    if not isinstance(got, torch.Tensor) or not isinstance(want, torch.Tensor):
        return {"ok": False, "reason": f"non-tensor output: {type(got)} vs {type(want)}"}
    if got.shape != want.shape:
        return {"ok": False, "reason": f"shape {tuple(got.shape)} != {tuple(want.shape)}"}
    err = (got.float() - want.float()).abs().max().item()
    ok = bool(torch.allclose(got.float(), want.float(), atol=atol, rtol=rtol))
    return {"ok": ok, "max_abs_err": err}


def time_eager(task: dict, warmup: int = 25, rep: int = 100) -> float:
    """p50 ms of the eager model — the per-task baseline."""
    from triton.testing import do_bench

    model, inputs = task["model"], task["inputs"]
    with torch.no_grad():
        return float(do_bench(lambda: model(*inputs), warmup=warmup, rep=rep))


def sweep_row(path: str | Path, atol: float = 0.01, rtol: float = 0.01, time: bool = True) -> dict:
    """One task of the sm_121 compile sweep: load, forward, (optionally
    baseline-time). Any failure becomes {ok: False, reason} — the sweep's
    job is classification, not crash propagation."""
    row = {"task": Path(path).stem, "ok": True, "reason": ""}
    try:
        task = load_task(path)
        out = eager_forward(task)
        # determinism within the TASK'S numerical tolerance (not bitwise):
        # cudnn algo selection legitimately jitters call-to-call on
        # conv_transpose (7 tasks excluded by a bitwise bar on the first
        # sweep run — harness artifact, not an sm_121 failure); an
        # RNG-in-model bug still fails a 0.01-tolerance comparison
        out2 = eager_forward(task)
        det = check_output(out, out2, atol=atol, rtol=rtol)
        row["determinism"] = det["ok"]
        if not det["ok"]:
            row["ok"] = False
            row["reason"] = "non-deterministic beyond task tolerance"
        if time and row["ok"]:
            row["eager_p50_ms"] = round(time_eager(task), 4)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - sweep classifies, never crashes
        row["ok"] = False
        row["reason"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    return row
