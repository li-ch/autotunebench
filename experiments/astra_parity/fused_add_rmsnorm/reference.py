"""Reference (stock SGLang) path for the fused_add_rmsnorm parity task.

Stock kernel from the ar-engine:sglang image; Astra measured against
exactly this (Anjiang-Wei/Astra test/rms/rmsnorm_test.py imports
sgl_kernel and prefers sgl_fused_add_rmsnorm, falling back to
fused_add_rmsnorm; arXiv:2509.07506v2 Section 3.2).

Runs only inside the ar-engine:sglang container (needs CUDA + sgl_kernel).
"""

from __future__ import annotations


def get_reference():
    import sgl_kernel

    fn = getattr(sgl_kernel, "sgl_fused_add_rmsnorm", None)
    if fn is None:
        fn = sgl_kernel.fused_add_rmsnorm

    def reference(x, r, w, eps=1e-5):
        """Stock call: in-place on clones handed in by the bench harness."""
        fn(x, r, w, eps)
        return x

    return reference
