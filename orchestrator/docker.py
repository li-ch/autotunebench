"""Shared docker flag core for candidate containers (D9, owner decision
2026-09-15).

One source of truth imported by BOTH candidate dispatch paths — the C2
sandbox runner (sandbox/runner.py, argv form) and the orchestrator's SSH
executor (orchestrator/executor.py, shell-fragment form) — so the two
flag sets cannot drift apart again. This exact core is the set proven
live on dgx-spark-1 (IP1 re-eval: 53/53 KernelBench candidates,
2026-09-14).

Load-bearing properties (plans/away-2026-09-14-overnight/state/idle_work/
IP1-eval-variance.md):

- NO --tmpfs mounts: docker mounts tmpfs noexec by default, so Triton's
  JIT'd cuda_utils.so under TRITON_CACHE_DIR=/tmp/... raises
  "ImportError: failed to map segment from shared object" — the sandbox
  runner's pre-D9 set failed 14/14 probe tasks that way.
- --user 0:0: matches the proven executor dispatch (and lets candidates
  write JIT caches and out/result.json regardless of the image uid).
"""

from __future__ import annotations

# Common flag core for every candidate container. Order-stable; extend
# only with flags first proven on the executor path.
CONTAINER_FLAG_CORE: list[str] = [
    "--network=none",
    "--gpus",
    "all",
    "--entrypoint",
    "",
    "--user",
    "0:0",
    "-e",
    "HF_HUB_OFFLINE=1",
]


def shell_flag_core() -> str:
    """The core as an sh fragment for the executor's ssh command strings
    (the empty --entrypoint argument rendered as "")."""
    return " ".join(arg if arg else '""' for arg in CONTAINER_FLAG_CORE)
