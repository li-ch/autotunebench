"""Task 4.2b pipeline tests — spec C4 acceptance + score() contract.

Spec acceptance (design doc C4, verbatim intent): given synthetic NCU
metrics (DRAM 90%, occupancy 20%), the output is
``bottleneck_class == "memory-bound"`` with a non-empty hint. The GB10
fixtures exercise the same path on real P3 counter signatures, and the
sparse fixture drives the spec failure table's ``<14 metrics => low
hint confidence`` rule.
"""

from pathlib import Path

import pytest

from asi.build_asi import build_asi
from asi.hints import LOW_CONFIDENCE_METRICS
from asi.score import load_milestone_bins, score
from harness.kernel_bench import fair_score_bins

FIXTURES = Path(__file__).parent / "fixtures"
SCHEMA_KEYS = {"mechanism", "suggestion", "expected_effect", "confidence"}


def load(name: str) -> str:
    return (FIXTURES / name).read_text()


# --- spec acceptance ---------------------------------------------------


def test_spec_acceptance_synthetic_memory_bound():
    asi = build_asi(ncu_csv=load("synthetic_memory_bound.csv"))
    assert asi["bottleneck_class"] == "memory-bound"
    assert asi["hints"], "hint must be non-empty (spec C4 acceptance)"
    for hint in asi["hints"]:
        assert SCHEMA_KEYS <= set(hint)
        assert hint["confidence"] in {"low", "medium", "high"}
    assert asi["metrics_available"] >= LOW_CONFIDENCE_METRICS
    assert asi["hints"][0]["confidence"] == "high"


def test_gb10_gemm_hints_carry_numeric_evidence():
    asi = build_asi(ncu_csv=load("gb10_p3_kernels.csv"))
    assert asi["bottleneck_class"] == "memory-bound"
    suggestion = asi["hints"][0]["suggestion"]
    assert "57.5%" in suggestion  # LTS/compute-memory peak pct from P3
    assert "44.8%" in suggestion  # compute pct rounded


def test_sparse_counters_force_low_confidence():
    """Spec failure table: <14 available metrics => low hint confidence."""
    asi = build_asi(ncu_csv=load("gb10_sparse.csv"))
    assert asi["metrics_available"] < LOW_CONFIDENCE_METRICS
    assert asi["bottleneck_class"] == "latency"
    assert asi["hints"]
    assert all(h["confidence"] == "low" for h in asi["hints"])


# --- score() -----------------------------------------------------------


@pytest.mark.parametrize(
    "speedup,expected",
    [
        (0.42, "<1.0"),
        (0.99, "<1.0"),
        (1.0, ">=1.0"),
        (1.0499, ">=1.0"),
        (1.05, ">=1.05"),
        (1.19, ">=1.05"),
        (1.2, ">=1.2"),
        (1.49, ">=1.2"),
        (1.5, ">=1.5"),
        (9.9, ">=1.5"),
    ],
)
def test_score_bins_match_spec_enums(speedup, expected):
    result = {"timing": {"speedup_vs_baseline": speedup}}
    assert score(result, [1.0, 1.05, 1.2, 1.5]) == expected


def test_score_default_bins_come_from_gates_yaml():
    """Single source of truth: no bins arg -> config/gates.yaml read."""
    result = {"timing": {"speedup_vs_baseline": 1.06}}
    assert score(result) == ">=1.05"
    assert load_milestone_bins() == [1.0, 1.05, 1.2, 1.5]


def test_score_agrees_with_harness_binning():
    """score() delegates labeling — the repo keeps one binning impl."""
    for speedup in (0.3, 1.0, 1.049, 1.05, 1.1, 1.2, 1.4999, 1.5, 3.0):
        result = {"timing": {"speedup_vs_baseline": speedup}}
        assert score(result) == fair_score_bins(speedup, load_milestone_bins())


def test_score_rejects_unscorable_results():
    with pytest.raises(ValueError, match="speedup_vs_baseline"):
        score({})
    with pytest.raises(ValueError, match="null"):
        score({"timing": {"speedup_vs_baseline": None}})


def test_loop_bins_fallback_reads_gates_yaml():
    """SearchLoop no longer hardcodes bins (spec C4 single source)."""
    import inspect

    from agents.loop import SearchLoop

    src = inspect.getsource(SearchLoop.__init__)
    assert "load_milestone_bins" in src
    assert "[1.0, 1.05, 1.2, 1.5]" not in src
