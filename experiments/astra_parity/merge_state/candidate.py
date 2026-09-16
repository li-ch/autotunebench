"""Candidate path for the merge_state parity task.

JIT-builds candidate.cu (torch cpp_extension, same flags Astra used:
-O3 --use_fast_math -std=c++17, per Anjiang-Wei/Astra test/merge/
merge_test.py) and exposes a callable with the reference's shape.
GPU/container only — importing this on the Mac raises.
"""

from __future__ import annotations

import pathlib

import torch
from torch.utils.cpp_extension import load

_HERE = pathlib.Path(__file__).resolve().parent


def get_candidate():
    ext = load(
        name="astra_parity_merge_state",
        sources=[str(_HERE / "candidate.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
        verbose=False,
    )

    def candidate(v_a, s_a, v_b, s_b):
        v_out = torch.empty_like(v_a)
        s_out = torch.empty_like(s_a)
        ext.merge_state(v_a, s_a, v_b, s_b, v_out, s_out)
        return v_out, s_out

    return candidate
