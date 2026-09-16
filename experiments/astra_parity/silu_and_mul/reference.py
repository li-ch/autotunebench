"""Reference (stock SGLang) path for the silu_and_mul parity task.

Stock kernel from the ar-engine:sglang image; Astra measured against
exactly this (Anjiang-Wei/Astra test/silu/test_silu.py imports
sgl_kernel.silu_and_mul as the baseline; arXiv:2509.07506v2
Section 3.2).

Runs only inside the ar-engine:sglang container (needs CUDA + sgl_kernel).
"""

from __future__ import annotations


def get_reference():
    import sgl_kernel

    fn = sgl_kernel.silu_and_mul

    def reference(x_full):
        """Stock call: returns out = silu(x) * gate, [B, 2D] -> [B, D]."""
        return fn(x_full)

    return reference
