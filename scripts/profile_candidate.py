"""NCU profiling entry for ratchet-kept candidates (owner decision D3c).

Runs INSIDE the candidate container under NCU:

    ncu --set detailed --target-processes all --csv --page raw \
        python3 scripts/profile_candidate.py --task <id>

Loads the task module and runs ONLY the candidate on the largest
benchmark shape a few times — the reference must not appear in the
profile, so build_asi's dominant-kernel pick describes the candidate.
NCU's CSV report goes to stdout; nothing else prints.
"""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/workspace")

import torch
import yaml

from harness.kernel_bench import load_module, resolve_task_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    args = ap.parse_args()

    tdir = resolve_task_dir(args.task)
    cfg = yaml.safe_load((tdir / "task.yaml").read_text())
    mod = load_module(tdir / cfg["entry"])
    shape = max((tuple(s) for s in cfg["shapes"]), key=lambda s: __import__("math").prod(s))
    x = torch.randn(*shape, device="cuda", dtype=torch.float32)
    for _ in range(5):
        mod.candidate(x)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
