"""Reference (stock SGLang) path for the merge_state parity task.

The paper names this kernel merge_attn_states_lse; SGLang ships it as
sgl_kernel.merge_state, which is exactly the baseline Astra measured
against (Anjiang-Wei/Astra test/merge/merge_test.py imports
sgl_kernel.merge_state as "base"; arXiv:2509.07506v2 Section 3.2:
"speedups relative to the original SGLang kernels").

Runs only inside the ar-engine:sglang container (needs CUDA + sgl_kernel).
"""

from __future__ import annotations

import torch


def get_reference():
    import sgl_kernel

    # Stage-3 diagnosis (2026-09-15): the pinned image's sgl_kernel
    # (0.4.6.post1, SGLang v0.5.19) ships the stock two-branch LSE merge as
    # `merge_state_v2` — SGLang's own attention backend imports exactly that
    # (srt/layers/attention/flashattention_backend.py). Pre-recorded risk
    # (b) fired in rename form; binding to the stock op of the pinned image
    # per the program's reference definition.
    merge = getattr(sgl_kernel, "merge_state", None)
    if merge is None:
        merge = sgl_kernel.merge_state_v2

    def reference(v_a, s_a, v_b, s_b):
        """Stock call: returns (v_out, s_out), outputs allocated by SGLang."""
        try:
            return merge(v_a, s_a, v_b, s_b)
        except TypeError:
            # sgl_kernel variants that take explicit out tensors.
            v_out = torch.empty_like(v_a)
            s_out = torch.empty_like(s_a)
            merge(v_a, s_a, v_b, s_b, v_out, s_out)
            return v_out, s_out

    return reference
