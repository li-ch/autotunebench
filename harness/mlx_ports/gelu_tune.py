"""gelu_tune algorithm-level MLX port (Phase 6 Track C, C2a chunk 3).

Ports, in mx ops:
  reference — experiments/gelu_tune/reference.py:
              F.gelu(x, approximate='tanh')
  baseline  — the naive seed candidate (task.py @ HEAD): the identical
              tanh formulation; this is what the GB10 pilot measured its
              speedup_vs_baseline against (executor first-kept injection)
              and what --impl baseline re-derives on the Mac (per-device
              baseline re-derivation, D6-9-A).
  candidate — committed pilot-best variant
              01a09e4f-3c1d-72f5-9f0a-8eb23fe17733 (pdb; status committed,
              score_bin >=1.5, GB10 speedup_vs_baseline 11.03x): its
              math-order tweak tanh(z) = 1 - 2/(exp(2z)+1), constants
              identical.

Provenance: the variant's semantic_delta is "Session 11 drops the 2D
vectorized tile and dual-tile-size logic for a simpler single-shape
per-program layout with a math-order tweak and fast contiguous path."
The committed artifact is a Triton kernel and CANNOT run on Metal — this
module ports its ALGORITHM (binding scope, D6-9-A), never the artifact.
Formulations are verbatim from the C1 probe
(experiments/mlx_probe/correctness_probe.py; all ports passed 5/5 shapes
vs the torch expectation, max_abs_err <= 4.77e-07).
"""

from __future__ import annotations

import mlx.core as mx

A = 0.7978845608028654  # sqrt(2/pi)
B = 0.044715


def reference(x: mx.array) -> mx.array:
    inner = A * (x + B * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


def baseline(x: mx.array) -> mx.array:
    return reference(x)  # task.py naive seed: identical formulation


def candidate(x: mx.array) -> mx.array:
    x2 = x * x
    inner = A * (x + B * x * x2)
    e = mx.exp(2.0 * inner)
    t = 1.0 - 2.0 / (e + 1.0)
    return 0.5 * x * (1.0 + t)
