"""Candidate path for the fused_add_rmsnorm parity task.

JIT-builds candidate.cu (torch cpp_extension, Astra's flags) and exposes
the reference's call shape. GPU/container only.
"""

from __future__ import annotations

import pathlib

from torch.utils.cpp_extension import load

_HERE = pathlib.Path(__file__).resolve().parent


def get_candidate():
    ext = load(
        name="astra_parity_fused_add_rmsnorm",
        sources=[str(_HERE / "candidate.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
        verbose=False,
    )

    def candidate(x, r, w, eps=1e-5):
        ext.sgl_fused_add_rmsnorm(x, r, w, eps, False)
        return x

    return candidate
