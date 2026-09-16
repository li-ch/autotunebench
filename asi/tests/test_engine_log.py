"""Task 4.2c tests: engine-log ASI path + the M11 ablation switch.

Fixtures are trimmed excerpts of the REAL capture from the pinned
ar-engine:vllm image on dgx-spark-2 (2026-09-14, spec-decode ON ngram/4;
observability/engine-log-capture-2026-09-14*.txt) — the validation the M1
review deferred. Synthetic lines (clearly marked) cover the branches the
capture did not exercise: preemption events and nonzero queue depth.
"""

from pathlib import Path

import pytest

from asi.build_asi import build_asi
from asi.engine_log import classify_engine, parse_engine_log

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text()


# --- parse: real capture, spec-decode ON ------------------------------


def test_parse_real_spec_on_capture():
    signals = parse_engine_log(load("engine_spec_on.txt"))
    assert signals["queue_depth_mean"] == 0.0  # all 6 stat lines: Waiting 0
    assert signals["running_mean"] == pytest.approx(16 / 6)  # 3,3,3,3,3,1
    assert signals["kv_util_pct"] == 0.0
    assert signals["preempt_count"] == 0
    # last SpecDecoding line: length 2.00, avg draft acceptance 25.0%
    assert signals["spec_accept_length"] == pytest.approx(2.00)
    assert signals["spec_acceptance_rate"] == pytest.approx(0.25)
    assert signals["prefix_cache_hit_rate_pct"] == pytest.approx(32.2)


def test_parse_real_tiny_kv_capture():
    signals = parse_engine_log(load("engine_tiny_kv.txt"))
    assert signals["running_mean"] == pytest.approx(16.0)
    assert signals["kv_util_pct"] == pytest.approx((0.6 + 1.2 + 1.8) / 3)
    assert signals["preempt_count"] == 0  # KV never pressured — honest zero
    assert signals["spec_acceptance_rate"] is None  # no spec lines in phase B


def test_parse_empty_log_returns_all_none():
    signals = parse_engine_log("(APIServer pid=1) INFO: nothing here\n")
    assert signals["queue_depth_mean"] is None
    assert signals["preempt_count"] == 0
    assert all(signals[k] is None for k in ("running_mean", "kv_util_pct", "spec_acceptance_rate"))


# --- parse: synthetic branches the capture did not hit -----------------
# (no preemption event and no nonzero Waiting occurred even at tiny KV;
# formats per vLLM scheduler preemption logging, disclosed in engine_log)


def test_parse_preemption_events_synthetic():
    log = (
        "INFO Sequence group 12 is preempted (PreemptionMode.RECOMPUTE) "
        "because the scheduler is under memory pressure.\n"
        "INFO Sequence group 13 is preempted by priority.\n"
    )
    assert parse_engine_log(log)["preempt_count"] == 2


def test_parse_nonzero_queue_synthetic():
    log = ("Engine 000: x, Running: 4 reqs, Waiting: 2 reqs, GPU KV cache usage: 12.5%\n") * 4
    signals = parse_engine_log(log)
    assert signals["queue_depth_mean"] == pytest.approx(2.0)
    assert signals["kv_util_pct"] == pytest.approx(12.5)


# --- classify + build_asi engine path ---------------------------------


def test_classify_engine_spec_ineffective_on_real_capture():
    verdict = classify_engine(parse_engine_log(load("engine_spec_on.txt")))
    assert verdict["bottleneck_class"] == "spec-ineffective"  # accept 0.25
    assert "missing_metrics" in verdict


def test_classify_engine_kv_pressure():
    assert classify_engine({"preempt_count": 1})["bottleneck_class"] == "kv-pressure"
    assert (
        classify_engine({"kv_util_pct": 95.0, "preempt_count": 0})["bottleneck_class"]
        == "kv-pressure"
    )


def test_classify_engine_queue_bound_and_balanced():
    assert classify_engine({"queue_depth_mean": 3.0})["bottleneck_class"] == "queue-bound"
    balanced = classify_engine(
        {"queue_depth_mean": 0.0, "kv_util_pct": 10.0, "spec_acceptance_rate": 0.9}
    )
    assert balanced["bottleneck_class"] == "balanced"


def test_build_asi_engine_log_path_real_capture():
    asi = build_asi(
        engine_log=load("engine_spec_on.txt"),
        bench_result={"speedup_vs_baseline": 1.02, "p50_ms": 30.0},
    )
    assert asi["source"] == "engine_log"
    assert asi["kernel"] is None
    assert asi["bottleneck_class"] == "spec-ineffective"
    assert asi["engine_signals"]["spec_acceptance_rate"] == pytest.approx(0.25)
    assert asi["hints"]
    assert asi["hints"][0]["confidence"] == "medium"  # engine skips <14 rule
    assert "--spec-tokens" in asi["hints"][0]["suggestion"]
    assert asi["bench"] == {"speedup_vs_baseline": 1.02, "p50_ms": 30.0}


def test_engine_asi_prompt_renders_within_budget():
    from asi.hints import PROMPT_TOKEN_BUDGET, asi_to_prompt, estimate_tokens

    asi = build_asi(engine_log=load("engine_spec_on.txt"))
    prompt = asi_to_prompt(asi)
    assert "bottleneck=spec-ineffective" in prompt
    assert "accept_rate=0.25" in prompt
    assert "queue=0" in prompt
    assert estimate_tokens(prompt) <= PROMPT_TOKEN_BUDGET


def test_build_asi_ncu_still_works_alongside():
    asi = build_asi(ncu_csv=load("synthetic_memory_bound.csv"))
    assert asi["source"] == "ncu"  # engine path did not disturb 4.2a/4.2b


# --- M11 ablation switch (asi.enabled) --------------------------------


def test_loop_asi_hook_disabled_returns_none(tmp_path):
    from agents.loop import SearchLoop

    loop = SearchLoop(
        repo=tmp_path,
        executor=None,
        router=None,
        conn=None,
        surface={},
        task_id="t",
        root=tmp_path,
        asi_enabled=False,
    )
    measurement = {
        "engine_log": load("engine_spec_on.txt"),
        "harness_result": {"timing": {"speedup_vs_baseline": 1.1}},
    }
    assert loop._build_asi(measurement) is None  # AD5 scalar mode, by config


def test_loop_asi_hook_enabled_builds_from_engine_log(tmp_path):
    from agents.loop import SearchLoop

    loop = SearchLoop(
        repo=tmp_path,
        executor=None,
        router=None,
        conn=None,
        surface={},
        task_id="t",
        root=tmp_path,
        asi_enabled=True,
    )
    measurement = {
        "engine_log": load("engine_spec_on.txt"),
        "harness_result": {"timing": {"speedup_vs_baseline": 1.1}},
    }
    asi = loop._build_asi(measurement)
    assert asi is not None
    assert asi["source"] == "engine_log"
    assert asi["bench"]["speedup_vs_baseline"] == 1.1


def test_loop_asi_hook_no_source_returns_none(tmp_path):
    from agents.loop import SearchLoop

    loop = SearchLoop(
        repo=tmp_path,
        executor=None,
        router=None,
        conn=None,
        surface={},
        task_id="t",
        root=tmp_path,
        asi_enabled=True,
    )
    assert loop._build_asi({"harness_result": {}}) is None
