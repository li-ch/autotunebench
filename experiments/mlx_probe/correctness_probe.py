"""C1 MLX probe, step 2: correctness path (Mac-local).

Question: does the C3 correctness path (harness/kernel_bench.py::
check_correctness — multi-shape randn inputs, allclose at the task's
recorded atol/rtol, max_abs_err) port to MLX for one real task?

Task: experiments/gelu_tune (task.yaml shapes/atol/rtol used verbatim).
PyTorch stays the source of shapes/inputs (torch.manual_seed(0);
torch.randn fp32, CPU — the harness tests' own convention); the recorded
PyTorch expectation is reference.py's F.gelu(approximate="tanh").

MLX side ports:
  - reference port: the same tanh-GELU formula via mx ops (mx.tanh)
  - candidate port A ("seed"): the naive formula from task.py via mx ops
  - candidate port B ("winner formulation"): the pilot-best variant's
    math-order tweak — tanh(z) = 1 - 2/(exp(2z)+1) — as committed in
    pdb variant 01a09e4f-3c1d-72f5-9f0a-8eb23fe17733 (the Triton kernel
    itself cannot run on MLX; this ports its *formulation*)

Bonus operator-coverage check: kb_frontier_41_Max_Pooling_1D semantics
(nn.MaxPool1d k=8 s=1 p=4 d=3) on a REDUCED shape (full 64x192x65536 =
3.2 GB + 8x gather would be needlessly heavy for a spike; semantics are
shape-independent). MLX has no native pooling op — the port is a manual
masked gather + max-reduce, which is itself a coverage finding.

Writes results/correctness.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
TASK = HERE.parent / "gelu_tune"
OUT = HERE / "results" / "correctness.json"


# ---------------------------------------------------------------- gelu ports
def gelu_ref_mlx(x: mx.array) -> mx.array:
    """Port of reference.py: F.gelu(x, approximate='tanh'), via mx.tanh."""
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


def gelu_seed_cand_mlx(x: mx.array) -> mx.array:
    """Port of task.py's naive seed candidate (pure-torch formula -> mx)."""
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + mx.tanh(inner))


def gelu_winner_cand_mlx(x: mx.array) -> mx.array:
    """Port of the pilot-best variant's formulation (no tanh op; exp-based):
    tanh(z) = 1 - 2 / (exp(2z) + 1), constants identical."""
    x2 = x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x * x2)
    e = mx.exp(2.0 * inner)
    t = 1.0 - 2.0 / (e + 1.0)
    return 0.5 * x * (1.0 + t)


# ------------------------------------------------------------- maxpool port
def maxpool1d_mlx(x: mx.array, k=8, stride=1, pad=4, dil=3) -> mx.array:
    """Port of kb_frontier_41 reference semantics (nn.MaxPool1d k8 s1 p4 d3)
    via masked gather + max-reduce. MLX has no native pooling op."""
    import numpy as _np

    B, C, L = x.shape
    O = (L + 2 * pad - dil * (k - 1) - 1) // stride + 1
    offs_o = _np.arange(O)[:, None]          # (O,1)
    offs_j = _np.arange(k)[None, :]          # (1,k)
    idx = offs_o - pad + offs_j * dil         # (O,k) input indices
    mask = (idx >= 0) & (idx < L)
    idx_cl = _np.clip(idx, 0, L - 1)
    idx_m = mx.array(idx_cl)                  # (O,k) int
    # gather along the last axis: (B, C, L) -> (B, C, O, k)
    g = x[..., idx_m]
    g = mx.where(mx.array(mask), g, mx.array(-float("inf")))
    return g.max(axis=-1)


def agree(got: mx.array, want: mx.array, atol: float, rtol: float) -> dict:
    """Mirror of harness.kernel_bench.check_correctness inner loop."""
    got32, want32 = got.astype(mx.float32), want.astype(mx.float32)
    mx.eval(got32, want32)
    err = float(mx.abs(got32 - want32).max().item())
    ok = bool(mx.allclose(got32, want32, atol=atol, rtol=rtol))
    return {"ok": ok, "max_abs_err": err}


def main() -> None:
    torch.manual_seed(0)
    cfg = yaml.safe_load((TASK / "task.yaml").read_text())
    shapes = [tuple(s) for s in cfg["shapes"]]
    atol, rtol = cfg["atol"], cfg["rtol"]

    # PyTorch expectation anchor (reference.py verbatim)
    import importlib.util

    spec = importlib.util.spec_from_file_location("ref", TASK / "reference.py")
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)

    report: dict = {
        "task": "gelu_tune",
        "atol": atol,
        "rtol": rtol,
        "shapes": [list(s) for s in shapes],
        "input_source": "torch.manual_seed(0); torch.randn fp32 cpu (task.yaml shapes verbatim)",
        "expectation": "reference.py F.gelu(approximate='tanh') evaluated in torch (cpu)",
        "per_shape": [],
        "mlx_vs_torch": {
            "reference_port": {"passed_shapes": 0, "total_shapes": len(shapes), "max_abs_err": 0.0},
            "seed_candidate_port": {"passed_shapes": 0, "total_shapes": len(shapes), "max_abs_err": 0.0},
            "winner_candidate_port": {"passed_shapes": 0, "total_shapes": len(shapes), "max_abs_err": 0.0},
        },
        "mlx_internal_check": {  # what check_correctness actually compares on-device
            "seed_candidate_vs_reference": {"passed_shapes": 0, "total_shapes": len(shapes), "max_abs_err": 0.0},
            "winner_candidate_vs_reference": {"passed_shapes": 0, "total_shapes": len(shapes), "max_abs_err": 0.0},
        },
    }

    for shape in shapes:
        x_t = torch.randn(*shape, dtype=torch.float32)  # PyTorch: source of inputs
        want_np = ref_mod.reference(x_t).numpy()         # recorded expectation
        x_m = mx.array(x_t.numpy())                      # same bytes into MLX
        want_m = mx.array(want_np)

        row: dict = {"shape": list(shape)}
        ports = {
            "reference_port": gelu_ref_mlx(x_m),
            "seed_candidate_port": gelu_seed_cand_mlx(x_m),
            "winner_candidate_port": gelu_winner_cand_mlx(x_m),
        }
        for name, out in ports.items():
            a = agree(out, want_m, atol, rtol)
            row[name] = a
            agg = report["mlx_vs_torch"][name]
            agg["passed_shapes"] += int(a["ok"])
            agg["max_abs_err"] = max(agg["max_abs_err"], a["max_abs_err"])
        # internal (device-local) checks: candidate vs reference, both MLX
        for cname, out in (
            ("seed_candidate_vs_reference", ports["seed_candidate_port"]),
            ("winner_candidate_vs_reference", ports["winner_candidate_port"]),
        ):
            a = agree(out, ports["reference_port"], atol, rtol)
            row[cname] = a
            agg = report["mlx_internal_check"][cname]
            agg["passed_shapes"] += int(a["ok"])
            agg["max_abs_err"] = max(agg["max_abs_err"], a["max_abs_err"])
        report["per_shape"].append(row)
        print(f"shape {shape}: "
              + " ".join(f"{k}={'OK' if v['ok'] else 'FAIL'}(err {v['max_abs_err']:.2e})"
                         for k, v in row.items() if k != "shape"))

    # ---- bonus: maxpool operator-coverage check (reduced shape, disclosed)
    mp_shape = (4, 8, 4096)
    x_mp = torch.randn(*mp_shape, dtype=torch.float32)
    want_mp = torch.nn.MaxPool1d(8, 1, 4, 3, False)(x_mp).numpy()
    got_mp = maxpool1d_mlx(mx.array(x_mp.numpy()))
    mp = agree(got_mp, mx.array(want_mp), atol, rtol)
    report["bonus_maxpool1d"] = {
        "task": "kb_frontier_41_Max_Pooling_1D",
        "shape": list(mp_shape),
        "deviation": "reduced from (64,192,65536); semantics shape-independent; full shape is 3.2 GB fp32 + 8x gather",
        "note": "MLX has no native pooling op — manual masked-gather port",
        **mp,
    }
    print(f"maxpool1d (reduced {mp_shape}): {'OK' if mp['ok'] else 'FAIL'} err {mp['max_abs_err']:.2e}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))
    ok_all = all(
        v["passed_shapes"] == v["total_shapes"]
        for sect in ("mlx_vs_torch", "mlx_internal_check")
        for v in report[sect].values()
    ) and mp["ok"]
    report_ok = "PASS" if ok_all else "FAIL"
    print(f"correctness probe: {report_ok}")
    OUT.write_text(json.dumps({**report, "verdict": report_ok}, indent=1))


if __name__ == "__main__":
    main()
