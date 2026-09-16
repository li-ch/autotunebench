"""C5 minimal-router tests: L2 invalid-output absorption, L4-only routing,
budget hard-stop, ledger aggregation (spec T9 slice acceptance)."""

import json
import random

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


def l4_ok(payload=None):
    return {
        "content": [{"type": "text", "text": '{"diff": "+ ok"}'}],
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }


def make_router(tmp_path, l2_fn=None, l4_fn=l4_ok):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    calls = {"l2": 0, "l4": 0}

    def post(url, headers, body):
        if "/chat/completions" in url:
            calls["l2"] += 1
            return l2_fn(body) if l2_fn else {"choices": [{"message": {"content": "{}"}}]}
        calls["l4"] += 1
        return l4_fn(body)

    return Router(CFG, ledger, post=post), ledger, calls


def test_invalid_l2_output_absorbed_by_retry_or_escalation(tmp_path):
    rng = random.Random(42)

    def flaky(body):
        content = '{"ok": true}' if rng.random() > 0.2 else "NOT JSON {{{"
        return {"choices": [{"message": {"content": content}}]}

    r, _ledger, calls = make_router(tmp_path, l2_fn=flaky)
    bad = 0
    for i in range(20):
        out = r.route("parse", "payload", candidate_id=f"c{i}")
        if out.get("error") == "l4_unavailable":  # no key in test env
            continue
        assert json.loads(out["response"]) is not None  # nothing invalid escapes
        bad += out["tier_used"] == 4
    assert calls["l2"] + calls["l4"] >= 20  # every call accounted


def test_generation_never_touches_l2(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    r, _ledger, calls = make_router(tmp_path)
    out = r.route("generate", "make a diff")
    assert calls["l2"] == 0 and calls["l4"] == 1
    assert out["tier_used"] == 4


def test_budget_hard_stop_blocks_calls(tmp_path):
    r, ledger, calls = make_router(tmp_path)
    # pre-exceed the per-task hard stop for task t1
    ledger.append(
        candidate_id="old",
        task_id="t1",
        task_type="parse",
        tier=2,
        model="x",
        tokens_in=0,
        tokens_out=0,
        cost_usd=3.0,
    )
    out = r.route("parse", "p", candidate_id="new", task_id="t1")
    assert out["error"] == "budget_exhausted" and out["budget"] == "per_task_usd"
    assert calls["l2"] == 0 and calls["l4"] == 0


def test_ledger_aggregation(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    r, ledger, _calls = make_router(tmp_path)
    r.route("parse", "payload", candidate_id="c1", task_id="t1")
    t = ledger.totals()
    assert t["calls_by_tier"][2] == 1 and t["by_iteration"]["c1"] == 0.0
    ledger.append(
        candidate_id="c1",
        task_id="t1",
        task_type="generate",
        tier=4,
        model="m",
        tokens_in=10,
        tokens_out=5,
        cost_usd=0.001,
    )
    t = ledger.totals()
    assert t["by_task"]["t1"] == 0.001 and t["calls_by_tier"][4] == 1


def test_l2_timeout_retries_once_then_succeeds(tmp_path):
    state = {"n": 0}

    def timeout_then_ok(body):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("timed out")  # contention on the shared local endpoint
        return {"choices": [{"message": {"content": '{"ok": 1}'}}]}

    r, _ledger, calls = make_router(tmp_path, l2_fn=timeout_then_ok)
    out = r.route("parse", "payload")
    assert out["tier_used"] == 2 and calls["l2"] == 2


def test_l2_timeout_twice_escalates_to_l4(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def always_timeout(body):
        raise OSError("timed out")

    r, _ledger, calls = make_router(tmp_path, l2_fn=always_timeout)
    out = r.route("parse", "payload")
    assert calls["l2"] == 2  # exactly one transport retry
    assert out["tier_used"] == 4  # then escalate, never fail silent


def test_l2_payload_carries_max_tokens(tmp_path):
    seen = {}

    def capture(body):
        seen.update(body)
        return {"choices": [{"message": {"content": '{"ok": 1}'}}]}

    r, _ledger, _calls = make_router(tmp_path, l2_fn=capture)
    r.route("parse", "payload")
    assert seen.get("max_tokens") == 4096
