"""G5 graduation driver for kernel tasks (session 8, D4).

Runs INSIDE the ar-candidate container on the OTHER box (cross-box retest,
spec C6 / gates.yaml AD2):

    python3 scripts/graduate_kernel.py --task gelu_tune \
        --candidate /workspace/best/task.py \
        --heldout /eval/gelu_tune/heldout_shapes.json \
        --baseline /workspace/baseline/task.py \
        --out /workspace/out/graduation.json

Measures, all on THIS box:
  - candidate correctness over the visible shapes (task.yaml) and the
    held-out shapes (box-side file, never in git — agent-invisible per C6)
  - fair timing: candidate vs the naive baseline candidate (per-box
    baseline; cross-box rule: compare ratios, never absolute ms)

The Mac-side caller feeds visible/heldout pass-rates + this box's pass
rate into gates.g5_graduation.check_g5_graduation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")

import torch
import yaml

from harness.kernel_bench import (
    check_correctness,
    fair_timing,
    resolve_task_dir,
)


def load_callable(path: Path, attr: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("mod_" + attr, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, attr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--candidate", required=True, help="best task.py (kept chain)")
    ap.add_argument("--baseline", required=True, help="HEAD task.py (naive base)")
    ap.add_argument("--heldout", required=True, help="box-side shapes json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tdir = resolve_task_dir(args.task)
    cfg = yaml.safe_load((tdir / "task.yaml").read_text())
    reference = load_callable(tdir / cfg["reference_entry"], "reference")
    candidate = load_callable(Path(args.candidate), "candidate")
    baseline = load_callable(Path(args.baseline), "candidate")

    visible = [tuple(s) for s in cfg["shapes"]]
    heldout = [tuple(s) for s in json.loads(Path(args.heldout).read_text())["shapes"]]

    vis = check_correctness(candidate, reference, visible, cfg["atol"], cfg["rtol"])
    held = check_correctness(candidate, reference, heldout, cfg["atol"], cfg["rtol"])
    big = max(visible, key=lambda s: __import__("math").prod(s))

    cand_t = fair_timing(candidate, reference, big)
    base_t = fair_timing(baseline, reference, big)

    result = {
        "task": args.task,
        "visible": vis,
        "heldout": held,
        "visible_rate": vis["passed_shapes"] / vis["total_shapes"],
        "heldout_rate": held["passed_shapes"] / held["total_shapes"],
        "candidate_p50_ms": cand_t["p50_ms"],
        "baseline_p50_ms": base_t["p50_ms"],
        # per-box ratio: candidate vs the SAME box's naive baseline
        "speedup_vs_box_baseline": base_t["p50_ms"] / cand_t["p50_ms"],
        "hw": {"gpu": torch.cuda.get_device_name(0)},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {k: result[k] for k in ("visible_rate", "heldout_rate", "speedup_vs_box_baseline")}
        )
    )
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
