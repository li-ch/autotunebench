"""Correctness-path tests for the C3 kernel harness (CPU-runnable on the Mac;
timing paths run live inside the candidate container on a Spark box)."""

import pytest
import torch

from harness.kernel_bench import check_correctness, fair_score_bins


def test_correctness_flags_bad_impl():
    torch.manual_seed(0)
    shapes = [(64, 4096), (256, 4096)]
    res = check_correctness(
        lambda x: x * 99.0,
        torch.nn.functional.gelu,
        shapes,
        atol=0.01,
        rtol=0.01,
        device="cpu",
    )
    assert res["passed_shapes"] == 0 and res["total_shapes"] == 2
    assert res["max_abs_err"] > 1.0


def test_correctness_passes_good_impl():
    torch.manual_seed(0)
    res = check_correctness(
        torch.nn.functional.gelu,
        torch.nn.functional.gelu,
        [(64, 4096)],
        atol=0.01,
        rtol=0.01,
        device="cpu",
    )
    assert res["passed_shapes"] == 1
    assert res["max_abs_err"] == 0.0


def test_correctness_detects_subtle_error():
    torch.manual_seed(0)
    # off by 2% of magnitude — must fail rtol=0.01/atol=0.01 for large values
    res = check_correctness(
        lambda x: x * 1.02, lambda x: x, [(128, 128)], atol=0.01, rtol=0.01, device="cpu"
    )
    assert res["passed_shapes"] == 0


@pytest.mark.parametrize(
    "speedup,expected",
    [
        (0.5, "<1.0"),
        (1.0, ">=1.0"),
        (1.02, ">=1.0"),
        (1.05, ">=1.05"),
        (1.2, ">=1.2"),
        (1.49, ">=1.2"),
        (1.5, ">=1.5"),
        (9.9, ">=1.5"),
    ],
)
def test_fair_score_bins_matches_spec_enums(speedup, expected):
    assert fair_score_bins(speedup, [1.0, 1.05, 1.2, 1.5]) == expected
