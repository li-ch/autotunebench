"""Task 4.2a tests: NCU CSV parse + GB10 roofline classification.

Fixtures:
- ``synthetic_memory_bound.csv`` — the spec's acceptance case (DRAM 90%,
  occupancy 20% -> memory-bound), kept verbatim in intent (design doc C4).
- ``gb10_p3_kernels.csv`` — GB10-realism pair trimmed from the P3 probe's
  raw CSV (`/tmp/p3_ncu_probe3.out`, 2026-09-11; sub-plan deviation #6):
  the torch randn kernel (nothing saturated -> latency) and the cutlass
  gemm (LTS 57.5% over compute 44.75% -> memory-bound, LTS/L2 vocabulary
  per owner decision D3b).
"""

from pathlib import Path

import pytest

from asi.build_asi import build_asi, parse_ncu_csv
from asi.roofline import classify

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text()


def gb10_records():
    return parse_ncu_csv(load("gb10_p3_kernels.csv"))


# --- parse -----------------------------------------------------------


def test_parse_skips_preamble_units_row_and_keeps_kernels():
    records = gb10_records()
    assert len(records) == 2
    names = [r["name"] for r in records]
    assert any("distribution_elementwise_grid_stride_kernel" in n for n in names)
    assert any("cutlass_80_tensorop_s1688gemm" in n for n in names)
    # no units-row record survived (it would carry None everywhere)
    assert all(r["metrics"]["gpu__time_duration.sum"] is not None for r in records)


def test_parse_string_cells_become_none():
    # launch__func_cache_config is a string enum ("CachePreferNone")
    records = gb10_records()
    assert all(r["metrics"]["launch__func_cache_config"] is None for r in records)


def test_parse_rejects_headerless_text():
    with pytest.raises(ValueError, match="no CSV header row"):
        parse_ncu_csv("==PROF== nothing to see\nplain text\n")


# --- roofline classification ----------------------------------------


def test_gb10_randn_kernel_is_latency():
    record = next(r for r in gb10_records() if "distribution_elementwise" in r["name"])
    verdict = classify(record["metrics"])
    assert verdict["bottleneck_class"] == "latency"
    ev = verdict["evidence"]
    assert ev["sm_occupancy_pct"] == pytest.approx(54.02)
    assert ev["stall_top"] == "long_scoreboard"
    assert ev["occupancy_limiter"] == "registers"  # min(4, 24, 16)
    assert ev["register_pressure"] == "low"  # 60 regs/thread
    # GB10 has no dram__* counters — the field exists but stays None (D3b)
    assert ev["dram_throughput_pct"] is None


def test_gb10_gemm_kernel_is_memory_bound():
    record = next(r for r in gb10_records() if "cutlass" in r["name"])
    verdict = classify(record["metrics"])
    assert verdict["bottleneck_class"] == "memory-bound"
    ev = verdict["evidence"]
    assert ev["lts_throughput_pct"] == pytest.approx(57.50)
    assert ev["gpu_compute_memory_throughput_pct"] == pytest.approx(57.50)
    assert ev["compute_throughput_pct"] == pytest.approx(44.75)
    assert ev["l2_hit_rate_pct"] == pytest.approx(91.96)
    assert ev["dram_throughput_pct"] is None  # no dram__* on GB10 (P3)
    assert ev["register_pressure"] == "high"  # 168 regs/thread
    assert ev["occupancy_limiter"] == "shared_mem"  # min(3, 24, 1)


def test_synthetic_spec_case_is_memory_bound():
    """Spec C4 acceptance: DRAM 90%, occupancy 20% -> memory-bound."""
    asi = build_asi(ncu_csv=load("synthetic_memory_bound.csv"))
    assert asi["bottleneck_class"] == "memory-bound"
    assert asi["evidence"]["dram_throughput_pct"] == pytest.approx(90.0)
    assert asi["evidence"]["sm_occupancy_pct"] == pytest.approx(20.0)
    # occupancy < 30 but memory-bound outranks it in the rule order


def test_classify_low_occupancy_unsaturated_is_occupancy():
    verdict = classify(
        {
            "sm__throughput.avg.pct_of_peak_sustained_elapsed": 25.0,
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": 20.0,
            "sm__warps_active.avg.pct_of_peak_sustained_active": 12.0,
        }
    )
    assert verdict["bottleneck_class"] == "occupancy"


def test_classify_compute_saturated_is_compute_bound():
    verdict = classify(
        {
            "sm__throughput.avg.pct_of_peak_sustained_elapsed": 85.0,
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": 40.0,
        }
    )
    assert verdict["bottleneck_class"] == "compute-bound"


def test_metrics_available_exposes_sparse_input():
    """The spec <14-metrics => low-confidence rule (4.2b) reads this count."""
    verdict = classify({"sm__throughput.avg.pct_of_peak_sustained_elapsed": 30.0})
    assert verdict["metrics_available"] < 14
    assert "sm__warps_active.avg.pct_of_peak_sustained_active" in verdict["missing_metrics"]


# --- build_asi --------------------------------------------------------


def test_build_asi_picks_dominant_kernel():
    records = gb10_records()
    asi = build_asi(
        ncu_csv=load("gb10_p3_kernels.csv"),
        bench_result={"speedup_vs_baseline": 1.03, "p50_ms": 41.2},
    )
    # cutlass gemm is the longer kernel (92896 ns vs 18304 ns)
    assert "cutlass_80_tensorop_s1688gemm" in asi["kernel"]["name"]
    assert asi["kernel"]["time_ns"] == pytest.approx(92896.0)
    assert asi["bottleneck_class"] == "memory-bound"
    assert asi["bench"] == {"speedup_vs_baseline": 1.03, "p50_ms": 41.2}
    assert len(records) == 2  # parse side effect unchanged


def test_build_asi_gb10_full_signal_counts_high():
    asi = build_asi(ncu_csv=load("gb10_p3_kernels.csv"))
    assert asi["metrics_available"] >= 14  # FULL-ASI floor (P3: 1020/1029)
    assert asi["asi_version"] == "1.0"
    assert asi["hints"]  # populated since Task 4.2b
    assert asi["engine_signals"] is None  # Task 4.2c


def test_build_asi_requires_a_source():
    with pytest.raises(ValueError):
        build_asi()


def test_build_asi_empty_csv_raises():
    with pytest.raises(ValueError, match="no CSV header row"):
        build_asi(ncu_csv="==PROF== Connected\n==PROF== Disconnected\n")
