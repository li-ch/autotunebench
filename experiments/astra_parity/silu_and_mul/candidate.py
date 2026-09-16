"""Candidate path for the silu_and_mul parity task.

JIT-builds candidate.cu (torch cpp_extension, Astra's flags) and exposes
the reference's call shape (returns the output tensor). GPU/container
only.
"""

from __future__ import annotations

import pathlib

import torch
from torch.utils.cpp_extension import load

_HERE = pathlib.Path(__file__).resolve().parent


def get_candidate():
    ext = load(
        name="astra_parity_silu_and_mul",
        sources=[str(_HERE / "candidate.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
        verbose=False,
    )

    def candidate(x_full):
        y = torch.empty(
            x_full.shape[0],
            x_full.shape[1] // 2,
            dtype=x_full.dtype,
            device=x_full.device,
        )
        ext.sgl_silu_mul(x_full, y)
        return y

    return candidate
