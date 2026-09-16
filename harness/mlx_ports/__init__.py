"""Algorithm-level MLX port registry (Phase 6 Track C, C2a chunk 3).

A port module (harness/mlx_ports/<task_id>.py) translates ONE committed
variant's algorithm — plus the task's reference and naive-baseline
formulations — into mx ops. Binding scope (owner decision D6-9-A;
protocol-notes 2026-09-16): algorithm-level ports only; the committed
Triton artifact never executes on Metal, ratios are re-derived per
device, and no NCU/ASI feedback exists on this path.

This package stays mlx-free at import time (ports are loaded lazily) so
mlx-less environments can import the registry for error paths.
"""

from __future__ import annotations

from importlib import import_module


def get_port(task_id: str):
    """Load the MLX port module for a task. The module must expose
    callable reference(x) and candidate(x); baseline(x) is required for
    the per-device baseline re-derivation run."""
    try:
        return import_module(f"harness.mlx_ports.{task_id}")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"no MLX port for task {task_id!r} "
            f"(expected harness/mlx_ports/{task_id}.py): {exc}"
        ) from None
