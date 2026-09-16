"""Phase 5 Task 5.1a tests: KernelBench adapter (CPU-side semantics)."""

from pathlib import Path

import pytest

from harness.kernelbench_adapter import check_output, load_task, sweep_row

TASK_SRC = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0

def get_inputs():
    return [torch.rand(4, 8)]

def get_init_inputs():
    return []
"""


def write_task(tmp_path, src=TASK_SRC):
    p = tmp_path / "1_double.py"
    p.write_text(src)
    return p


def test_load_task_cpu_shape(tmp_path):
    """The loader runs on CPU tensors too when cuda is absent (Mac tests):
    module structure and naming, not the .cuda() hop."""
    import torch

    p = write_task(tmp_path)
    if not torch.cuda.is_available():
        # replicate the loader minus the cuda hop (the box path covers .cuda())
        import importlib.util

        spec = importlib.util.spec_from_file_location("t", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(mod.Model) and callable(mod.get_inputs)
        return
    task = load_task(p)
    assert task["name"] == "1_double"
    assert task["inputs"][0].is_cuda
    out = task["model"](*task["inputs"])
    assert out.shape == (4, 8)


def test_check_output_semantics():
    import torch

    want = torch.tensor([1.0, 2.0])
    ok = check_output(want * 1.0001, want, atol=0.01, rtol=0.01)
    assert ok["ok"] and ok["max_abs_err"] < 0.001
    bad = check_output(torch.tensor([9.0]), want, atol=0.01, rtol=0.01)
    assert not bad["ok"] and "shape" in bad["reason"]
    nontensor = check_output("nope", want, atol=0.01, rtol=0.01)
    assert not nontensor["ok"] and "non-tensor" in nontensor["reason"]


def test_check_output_handles_tuples():
    import torch

    want = torch.tensor([1.0])
    assert check_output((want,), (want,), atol=0.01, rtol=0.01)["ok"]


def test_sweep_row_classifies_failures_never_crashes(tmp_path):
    """A task that raises at import still yields a classified row."""
    p = tmp_path / "2_broken.py"
    p.write_text("raise RuntimeError('arch intrinsic missing')\n")
    row = sweep_row(p, time=False)
    assert row["ok"] is False
    assert "RuntimeError" in row["reason"]


@pytest.mark.skipif(
    not Path("experiments/kernelbench_l1/kernelbench_tasks").exists(),
    reason="vendored tasks absent",
)
def test_vendored_task_files_present():
    tasks = sorted(Path("experiments/kernelbench_l1/kernelbench_tasks").glob("[0-9]*.py"))
    assert len(tasks) == 100
    assert Path("experiments/kernelbench_l1/kernelbench_tasks/UPSTREAM_LICENSE").exists()
