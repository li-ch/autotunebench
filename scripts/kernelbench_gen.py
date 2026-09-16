"""KernelBench L1 candidate generation (Phase 5, Task 5.1b, Mac-side).

Single-shot (pass@1) per task: give deepseek-flash the ORIGINAL task
source, ask for a drop-in optimized Model class (torch ops / torch.compile
/ Triton — anything correct), write the complete file to
experiments/kernelbench_l1/candidates/<task>.py. One format re-ask on a
bad reply (same policy as the search loop's proposer).

    python3 scripts/kernelbench_gen.py [--only <task-stem> ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASKS = ROOT / "experiments/kernelbench_l1/kernelbench_tasks"
CANDS = ROOT / "experiments/kernelbench_l1/candidates"

PROMPT = """You are optimizing a PyTorch model for NVIDIA GB10 (sm_121, arm64).
Below is a reference implementation. Rewrite the Model class to be as FAST
as possible while producing the SAME output within tolerance (atol=0.01,
rtol=0.01) on the same inputs.

Rules:
- Reply with ONE fenced ```python block containing the COMPLETE file:
  imports + `class Model(nn.Module)` with the same __init__ signature and
  forward signature. No get_inputs/get_init_inputs needed.
- Anything correct is allowed: fused torch ops, torch.compile, or a
  Triton kernel. Prefer the biggest genuine speedup.
- Do not change numerics beyond the tolerance; no caching of outputs.
- CRITICAL: reply with ONLY the fenced python block — no reasoning,
  no explanation, no text before or after the fence.

Reference task ({name}):
```python
{source}
```
"""


def _fence(text: str) -> str | None:
    """The complete-file fence: deepseek-flash thinks in prose first, so
    the first fence may hold only a helper kernel — prefer whichever
    fence defines class Model."""
    import re

    fences = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    for f in fences:
        if "class Model" in f:
            return f.strip()
    return fences[0].strip() if fences else None


def main() -> None:
    import yaml

    from router.ledger import Ledger
    from router.route import Router

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "router.yaml").read_text())
    router = Router(cfg, Ledger(ROOT / "router/ledger" / "ledger.jsonl"), key_root=ROOT)
    CANDS.mkdir(parents=True, exist_ok=True)

    tasks = sorted(TASKS.glob("*.py"))
    if args.only:
        tasks = [t for t in tasks if any(o in t.stem for o in args.only)]

    stats = {"generated": 0, "failed": 0}
    for i, task in enumerate(tasks, 1):
        out_path = CANDS / f"{task.stem}.py"
        if out_path.exists():
            stats["generated"] += 1
            continue  # resumable: keep already-generated candidates
        prompt = PROMPT.format(name=task.stem, source=task.read_text())
        cid = f"kbgen-{task.stem}"
        reply = router.route(
            "generate", prompt, candidate_id=cid, task_id="kernelbench_l1", max_tokens=16384
        )
        code = _fence(reply.get("response") or "")
        if code is None:  # one format re-ask
            reply = router.route(
                "generate",
                "Your previous reply had no complete fenced python block "
                "(it was cut off). Reply with ONLY the fenced block, no "
                "explanation. " + prompt[-2000:],
                candidate_id=cid,
                task_id="kernelbench_l1",
                max_tokens=16384,
            )
            code = _fence(reply.get("response") or "")
        if code and "class Model" in code:
            out_path.write_text(code + "\n")
            stats["generated"] += 1
            print(f"[{i}/{len(tasks)}] {task.stem}: generated", flush=True)
        else:
            stats["failed"] += 1
            print(f"[{i}/{len(tasks)}] {task.stem}: NO USABLE REPLY", flush=True)
    print(stats)


if __name__ == "__main__":
    main()
