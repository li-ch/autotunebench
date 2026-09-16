"""Task 4.3a tests: full L0-L5 table, query cap, L4 backoff, L2 mirror."""

import json

from router.ledger import Ledger
from router.route import Router

CFG = {
    "budgets": {
        "per_iteration_usd": {"warn": 0.60, "hard_stop": 1.00},
        "per_task_usd": {"warn": 1.20, "hard_stop": 2.40},
        "per_task_llm_queries": 3,  # tiny cap for the test; prod is 300
        "per_session_usd": {"hard_stop": 15.00},
    },
    "routing": {
        "l2_model": {"endpoint": "http://stub:1/v1", "name": "stub-q4"},
        "l4_model": {"provider": "anthropic", "name": "stub-l4"},
    },
}


def l4_ok(_body=None):
    return {
        "content": [{"type": "text", "text": '{"diff": "+ ok"}'}],
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }


def make_router(tmp_path, l2_fn=None, l4_fn=l4_ok, handlers=None, sleep=None):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    calls = {"l2": 0, "l4": 0}

    def post(url, headers, body):
        if "/chat/completions" in url:
            calls["l2"] += 1
            return l2_fn(body) if l2_fn else {"choices": [{"message": {"content": "{}"}}]}
        calls["l4"] += 1
        return l4_fn(body)

    r = Router(
        CFG,
        ledger,
        post=post,
        local_handlers=handlers,
        sleep=sleep if sleep is not None else (lambda _s: None),
    )
    return r, ledger, calls


# --- L0/L1/L3 deterministic layers -------------------------------------


def test_l0_compile_dispatch_no_llm(tmp_path):
    r, ledger, calls = make_router(
        tmp_path, handlers={"compile": lambda p: {"ok": True, "stderr": ""}}
    )
    out = r.route("compile", "def f(): pass", candidate_id="c", task_id="t")
    assert out["tier_used"] == 0 and out["cost_usd"] == 0.0
    assert out["response"]["ok"] is True
    assert "escalate_to" not in out
    assert calls["l2"] == 0 and calls["l4"] == 0
    assert ledger.records() == []  # ledger counts LLM calls only


def test_l0_compile_fail_escalates_to_efa_repair(tmp_path):
    r, _ledger, _calls = make_router(
        tmp_path, handlers={"compile": lambda p: {"ok": False, "stderr": "syntax"}}
    )
    out = r.route("compile", "def f(:", candidate_id="c", task_id="t")
    assert out["response"]["ok"] is False
    assert out["escalate_to"] == "repair"  # spec table 5-1: compile-fail -> EFA(L2)


def test_l1_correctness_fail_escalates_to_repair(tmp_path):
    r, _l, _c = make_router(
        tmp_path, handlers={"correctness": lambda p: {"ok": False, "max_abs_err": 0.5}}
    )
    out = r.route("correctness", "x", candidate_id="c", task_id="t")
    assert out["tier_used"] == 1 and out["escalate_to"] == "repair"


def test_l3_bench_has_no_escalation(tmp_path):
    r, _l, _c = make_router(tmp_path, handlers={"bench": lambda p: {"ok": False, "timeout": True}})
    out = r.route("bench", "x", candidate_id="c", task_id="t")
    assert out["tier_used"] == 3
    assert "escalate_to" not in out  # table 5-1: L3 escalation is "—"


def test_local_layer_runs_even_at_budget_exhaustion(tmp_path):
    r, ledger, _c = make_router(tmp_path, handlers={"compile": lambda p: {"ok": True}})
    ledger.append(
        candidate_id="old",
        task_id="t1",
        task_type="parse",
        tier=2,
        model="x",
        tokens_in=0,
        tokens_out=0,
        cost_usd=99.0,
    )
    out = r.route("compile", "x", candidate_id="c", task_id="t1")
    assert out["tier_used"] == 0  # deterministic layers are free: no gate
    llm = r.route("parse", "x", candidate_id="c", task_id="t1")
    assert llm["error"] == "budget_exhausted"  # LLM tiers still blocked


def test_local_handler_missing_is_reported(tmp_path):
    r, _l, _c = make_router(tmp_path)
    out = r.route("compile", "x")
    assert out["error"] == "local_handler_missing"


def test_local_layer_respects_max_tier(tmp_path):
    r, _l, _c = make_router(tmp_path, handlers={"bench": lambda p: {"ok": True}})
    assert r.route("bench", "x", max_tier=2)["error"] == "tier_unavailable"
    assert r.route("bench", "x", max_tier=3)["tier_used"] == 3


# --- per_task_llm_queries cap (spec MUST, 300 in prod config) ----------


def test_query_cap_blocks_llm_calls(tmp_path):
    r, ledger, calls = make_router(tmp_path)
    for i in range(3):  # cap is 3 in test CFG
        ledger.append(
            candidate_id=f"c{i}",
            task_id="t1",
            task_type="parse",
            tier=2,
            model="x",
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
        )
    out = r.route("parse", "p", candidate_id="new", task_id="t1")
    assert out["error"] == "budget_exhausted"
    assert out["budget"] == "per_task_llm_queries"
    assert calls["l2"] == 0 and calls["l4"] == 0


def test_query_cap_counts_per_task(tmp_path):
    r, ledger, _c = make_router(tmp_path)
    for i in range(3):
        ledger.append(
            candidate_id=f"c{i}",
            task_id="other",
            task_type="parse",
            tier=2,
            model="x",
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
        )
    out = r.route("parse", "p", candidate_id="new", task_id="t1")  # fresh task
    assert out["tier_used"] == 2


def test_ledger_totals_queries_by_task(tmp_path):
    ledger = Ledger(tmp_path / "l.jsonl")
    for _ in range(2):
        ledger.append(
            candidate_id="c",
            task_id="t",
            task_type="parse",
            tier=2,
            model="m",
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
        )
    assert ledger.totals()["queries_by_task"] == {"t": 2}


# --- L4 transport retry (transient-only, 3 attempts, 2 s/8 s backoff) ---


def test_l4_backoff_then_success(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    sleeps: list[float] = []

    def flaky(_body):
        if len(sleeps) < 2:  # fail until two backoffs have elapsed
            raise OSError("connection reset")
        return l4_ok()

    r, ledger, _c = make_router(tmp_path, l4_fn=flaky, sleep=sleeps.append)
    out = r.route("generate", "make a diff")
    assert out["tier_used"] == 4
    assert sleeps == [2, 8]  # TRANSPORT_BACKOFF_S schedule
    assert len(ledger.records()) == 1  # one successful call charged


def test_l4_api_failure_suspends_without_charging(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    sleeps: list[float] = []

    def dead(_body):
        raise OSError("network down")

    r, ledger, _c = make_router(tmp_path, l4_fn=dead, sleep=sleeps.append)
    out = r.route("generate", "make a diff")
    assert out["error"] == "l4_unavailable" and out["reason"] == "api_failure"
    assert sleeps == [2, 8]  # 3 attempts, 2 sleeps
    assert ledger.records() == []  # candidate suspends, budget untouched


# --- L2 reasoning_content mirror (fork-side defense, mirrored here) -----


def test_l2_empty_content_falls_back_to_reasoning_content(tmp_path):
    def thinking_body(_body):
        return {
            "choices": [{"message": {"content": "", "reasoning_content": json.dumps({"ok": True})}}]
        }

    r, _ledger, calls = make_router(tmp_path, l2_fn=thinking_body)
    out = r.route("parse", "p")
    assert out["tier_used"] == 2  # mirror saved it from paid escalation
    assert json.loads(out["response"]) == {"ok": True}
    assert calls["l4"] == 0


# --- L5 routes via the strong model at tier 5 ---------------------------


def test_arbiter_routes_at_tier_5(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    r, ledger, _calls = make_router(tmp_path)
    out = r.route("arbiter", "status...", max_tier=5, candidate_id="c", task_id="t")
    assert out["tier_used"] == 5
    assert ledger.records()[0]["tier"] == 5
    assert r.route("arbiter", "status...", max_tier=4)["error"] == "tier_unavailable"
