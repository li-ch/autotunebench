"""Astra parity harness structure (P4 stage 2, D3 redo 2026-09-15).

CPU-only checks: the three task dirs validate via run_parity.validate(),
the reported Astra numbers stay pinned to the paper's Table 2, and the
dispatch guard refuses spark-2 / unconfirmed GPU stage. No torch, no GPU.
"""

import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PARITY = HERE.parent / "experiments" / "astra_parity"

REPORTED_TABLE2 = {
    "merge_state": 1.26,
    "fused_add_rmsnorm": 1.25,
    "silu_and_mul": 1.46,
}
PAPER_SGL_NAMES = {
    "merge_state": "merge_attn_states_lse",
    "fused_add_rmsnorm": "fused_add_rmsnorm",
    "silu_and_mul": "silu_and_mul",
}


def _load_driver():
    spec = importlib.util.spec_from_file_location("astra_run_parity", PARITY / "run_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_passes():
    assert _load_driver().validate() == 0


def test_reported_speedups_pinned_to_paper_table2():
    import yaml

    for task, speed in REPORTED_TABLE2.items():
        spec = yaml.safe_load((PARITY / task / "task.yaml").read_text())
        assert spec["astra_reported"]["table2_speedup"] == speed, task
        assert spec["kernel_paper_name"] == PAPER_SGL_NAMES[task], task
        assert spec["astra_reported"]["hardware"] == "NVIDIA H100", task


def test_shapes_match_astra_test_scripts():
    import yaml

    merge = yaml.safe_load((PARITY / "merge_state" / "task.yaml").read_text())
    assert merge["shapes"] == [
        [512, 32, 256],
        [512, 40, 128],
        [768, 32, 256],
        [768, 40, 128],
        [512, 64, 128],
    ]
    silu = yaml.safe_load((PARITY / "silu_and_mul" / "task.yaml").read_text())
    assert silu["shapes"] == [
        [16, 4096],
        [32, 5120],
        [32, 8192],
        [16, 12288],
        [64, 8192],
    ]
    rms = yaml.safe_load((PARITY / "fused_add_rmsnorm" / "task.yaml").read_text())
    assert (128, 4096) in {tuple(s) for s in rms["shapes"]}
    assert (2048, 8192) in {tuple(s) for s in rms["shapes"]}


def test_dispatch_guards_refuse():
    driver = _load_driver()
    for argv, expect in (
        (["dispatch", "--host", "dgx-spark-2"], "AD6"),
        (["dispatch"], "orchestrator-gated"),
    ):
        sys.argv = ["run_parity.py", *argv]
        try:
            driver.main()
            raise AssertionError(f"{argv} should have refused")
        except SystemExit as exc:
            assert expect in str(exc.code), (argv, exc.code)
