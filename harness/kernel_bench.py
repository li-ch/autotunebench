"""C3 kernel harness: correctness (multi-shape allclose) then fair timing
(triton do_bench, warmup=25 before the timed window, L2 flush between reps
is do_bench's default zero-buffer write).

Runs ONLY inside the candidate container, invoked by the C2 runner:
    python /opt/ar/harness/kernel_bench.py --task <id> --out /workspace/out/result.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
from pathlib import Path

import torch


def hw_fingerprint() -> dict:
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        gpu, sm = torch.cuda.get_device_name(0), f"sm_{cap[0]}{cap[1]}"
    else:
        gpu, sm = None, None
    return {"gpu": gpu, "sm": sm, "torch": torch.__version__, "hostname": platform.node()}


def check_correctness(candidate, reference, shapes, atol, rtol, device="cuda") -> dict:
    passed, worst = 0, 0.0
    for shape in shapes:
        x = torch.randn(*shape, device=device, dtype=torch.float32)
        got, want = candidate(x), reference(x)
        err = (got - want).abs().max().item()
        worst = max(worst, err)
        passed += int(torch.allclose(got, want, atol=atol, rtol=rtol))
    return {"passed_shapes": passed, "total_shapes": len(shapes), "max_abs_err": worst}


def fair_score_bins(speedup: float, bins: list[float]) -> str:
    """Discrete milestone scoring (spec C6): reduces gradient-like gaming
    space. `bins` comes from config/gates.yaml:milestone_bins."""
    label = "<1.0"
    for b in bins:
        if speedup >= b:
            label = f">={b}"
    return label


def fair_timing(candidate, reference, shape, warmup=25, rep=100, device="cuda") -> dict:
    from triton.testing import do_bench  # available in the candidate image only

    x = torch.randn(*shape, device=device, dtype=torch.float32)
    cand_ms = do_bench(lambda: candidate(x), warmup=warmup, rep=rep)
    ref_ms = do_bench(lambda: reference(x), warmup=warmup, rep=rep)
    return {
        "cand_ms": cand_ms,
        "ref_ms": ref_ms,
        "speedup_vs_baseline": ref_ms / cand_ms,
        "repeats": rep,
        "p50_ms": cand_ms,
    }


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("task", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_task_dir(task_id: str) -> Path:
    """Task locations in priority order: direct task-dir mount at /workspace
    (live tests), worktree/repo mounted at /workspace (runner path), or a
    local checkout next to harness/."""
    candidates = [
        Path("/workspace"),
        Path("/workspace/experiments") / task_id,
        Path(__file__).resolve().parents[1] / "experiments" / task_id,
    ]
    for base in candidates:
        if (base / "task.py").exists():
            return base
    raise SystemExit(f"task {task_id}: task.py not found in any known location")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import yaml

    tdir = resolve_task_dir(args.task)
    cfg = yaml.safe_load((tdir / "task.yaml").read_text())
    mod = load_module(tdir / cfg["entry"])
    # reference_entry keeps the correctness anchor OUTSIDE the modification
    # surface (gelu_tune: reference.py is not diffable, so candidates
    # cannot weaken it); the default keeps single-file smoke tasks working
    ref_mod = load_module(tdir / cfg["reference_entry"]) if cfg.get("reference_entry") else mod

    shapes = [tuple(s) for s in cfg["shapes"]]
    correctness = check_correctness(
        mod.candidate, ref_mod.reference, shapes, cfg["atol"], cfg["rtol"]
    )
    timing = None
    if correctness["passed_shapes"] == correctness["total_shapes"]:
        timing = fair_timing(
            mod.candidate, ref_mod.reference, max(shapes, key=lambda s: __import__("math").prod(s))
        )

    result = {
        "task_id": args.task,
        "correctness": correctness,
        "timing": timing,
        "hw_fingerprint": hw_fingerprint(),
        "flags": {"unstable": False, "fallback_detected": False, "budget_exhausted": False},
        "seeds": None,  # engine tasks report paired seeds; kernel tasks none
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
