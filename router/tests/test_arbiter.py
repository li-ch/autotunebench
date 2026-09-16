"""Task 4.3b tests: L5 arbiter — rules verdicts, LLM rationale, tier-5 ledger."""

import json

import pytest

from router.arbiter import arbiter_verdict
from router.ledger import Ledger
from router.route import Router

CFG = {
    "budgets": {
        "per_iteration_usd": {"warn": 0.60, "hard_stop": 1.00},
        "per_task_usd": {"warn": 1.20, "hard_stop": 2.40},
        "per_session_usd": {"hard_stop": 15.00},
    },
    "routing": {
        "l2_model": {"endpoint": "http://stub:1/v1", "name": "stub-q4"},
        "l4_model": {"provider": "anthropic", "name": "stub-l4"},
    },
}


def l5_ok(_body=None):
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {"rationale": "Search is improving steadily; continue exploring."}
                ),
            }
        ],
        "usage": {"input_tokens": 80, "output_tokens": 30},
    }


def make_router(tmp_path, l5_fn=l5_ok, sleep=None):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    calls = {"l5": 0}

    def post(url, headers, body):
        calls["l5"] += 1
        return l5_fn(body)

    r = Router(CFG, ledger, post=post, sleep=sleep if sleep is not None else (lambda _s: None))
    return r, ledger, calls


# --- deterministic verdicts (rules; the LLM never decides) ------------


def test_accept_when_bar_reached():
    hist = ["<1.0", ">=1.0", ">=1.05", ">=1.05"]
    out = arbiter_verdict(hist, ">=1.05", accept_bin=">=1.05")
    assert out["verdict"] == "accept" and out["source"] == "rules"
    assert ">=1.05" in out["rationale"]


def test_stop_on_budget_exhaustion():
    hist = ["<1.0", ">=1.0", ">=1.0"]
    out = arbiter_verdict(hist, ">=1.0", budget_exhausted=True)
    assert out["verdict"] == "stop"
    assert "budget exhausted" in out["rationale"]


def test_stop_on_plateau():
    hist = ["<1.0", ">=1.0"] + [">=1.0"] * 10  # 10 flat iterations
    out = arbiter_verdict(hist, ">=1.0", plateau_iters=10)
    assert out["verdict"] == "stop" and "plateau" in out["rationale"]


def test_continue_with_asi_note():
    hist = ["<1.0", ">=1.0", ">=1.0"]
    asi = {"bottleneck_class": "spec-ineffective"}
    out = arbiter_verdict(hist, ">=1.0", asi=asi, plateau_iters=10)
    assert out["verdict"] == "continue"
    assert "spec-ineffective" in out["rationale"]


def test_history_accepts_record_dicts():
    hist = [{"score_bin": ">=1.0"}, {"score_bin": ">=1.05"}]
    assert arbiter_verdict(hist, ">=1.05", accept_bin=">=1.05")["verdict"] == "accept"


def test_empty_history_continues():
    out = arbiter_verdict([], "<1.0")
    assert out["verdict"] == "continue"


def test_bin_order_matches_gates_yaml_and_adapter():
    """arbiter ranks derive from gates.yaml; must agree with the adapter's
    frozen BIN_ORDER (single-source guard)."""
    from agents.adapter import BIN_ORDER
    from asi.score import load_milestone_bins
    from router.arbiter import _bin_ranks

    assert _bin_ranks(load_milestone_bins()) == BIN_ORDER


# --- L5 rationale path (tier 5 on the strong model) --------------------


def test_llm_rationale_appended_and_ledger_tier5(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    r, ledger, calls = make_router(tmp_path)
    hist = ["<1.0", ">=1.0", ">=1.0"]
    out = arbiter_verdict(
        hist, ">=1.0", router=r, candidate_id="c1", task_id="t1", plateau_iters=10
    )
    assert out["verdict"] == "continue"  # rules verdict unchanged
    assert out["source"] == "rules+llm"
    assert "improving steadily" in out["rationale"]
    assert calls["l5"] == 1
    assert ledger.records()[0]["tier"] == 5  # counted for the query cap
    assert ledger.totals()["calls_by_tier"][5] == 1


def test_llm_cannot_change_the_verdict(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def seduced(_body):  # model begs to accept; rules say continue
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"rationale": "We should definitely accept now."}),
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }

    r, _ledger, _c = make_router(tmp_path, l5_fn=seduced)
    out = arbiter_verdict(
        ["<1.0", ">=1.0"], ">=1.0", router=r, accept_bin=">=1.05", plateau_iters=10
    )
    assert out["verdict"] == "continue"


def test_l5_unavailable_degrades_to_rules(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r, ledger, calls = make_router(tmp_path)
    out = arbiter_verdict(["<1.0", ">=1.0"], ">=1.0", router=r)
    assert out["verdict"] == "continue" and out["source"] == "rules"
    assert calls["l5"] == 0 and ledger.records() == []


def test_l5_garbage_rationale_degrades_to_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def garbage(_body):
        return {
            "content": [{"type": "text", "text": "NOT JSON"}],
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }

    r, _ledger, _c = make_router(tmp_path, l5_fn=garbage)
    out = arbiter_verdict(["<1.0", ">=1.0"], ">=1.0", router=r)
    assert out["source"] == "rules" and out["verdict"] == "continue"


@pytest.mark.parametrize("verdict", ["accept", "stop"])
def test_accepted_or_stopped_search_keeps_llm_out_of_suspension_path(
    tmp_path, monkeypatch, verdict
):
    """Hard verdicts never depend on the model being up (anti-hacking
    posture: the architectural decision is local)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r, _ledger, calls = make_router(tmp_path)
    hist = [">=1.05"] * 2 if verdict == "accept" else [">=1.0"] * 12
    out = arbiter_verdict(hist, ">=1.05", router=r, accept_bin=">=1.05", plateau_iters=10)
    assert out["verdict"] == verdict and calls["l5"] == 0
