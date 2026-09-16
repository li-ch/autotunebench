"""Task 4.3b degraded-mode acceptance (spec C5, verbatim):

"Pull the API network, run 5 iterations, assert the system survives in
L2-degraded mode without burning GPU timeboxes."

API-pull simulation: no ANTHROPIC_API_KEY + L4 endpoint unreachable.
The L2 endpoint keeps serving (LM Studio is local, unaffected by an API
outage). The search loop must record its iterations as rejected, never
invoke the executor, and write zero ledger charges.
"""

import json
from pdb import store

from agents.loop import SearchLoop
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


class GPUCanary:
    """Executor stand-in: any invocation = GPU timebox burned = failure."""

    def __init__(self):
        self.calls = 0

    def run(self, *_a, **_kw):
        self.calls += 1
        raise AssertionError("executor invoked in degraded mode — GPU burned")


def make_router(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    l2_calls = []

    def post(url, headers, body):
        if "/chat/completions" in url:  # L2 (local) keeps working
            l2_calls.append(body)
            return {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}
        raise OSError("api.anthropic.com unreachable — network pulled")

    return Router(CFG, ledger, post=post, sleep=lambda _s: None), ledger, l2_calls


def test_degraded_five_iterations_survive_without_gpu(tmp_path, monkeypatch):
    router, ledger, _l2 = make_router(tmp_path, monkeypatch)
    executor = GPUCanary()
    conn = store.connect(tmp_path / "v.db")

    loop = SearchLoop(
        repo=tmp_path,
        executor=executor,
        router=router,
        conn=conn,
        surface={},
        task_id="degraded_t",
        kind="engine",
        root=tmp_path,
    )
    result = loop.run(5)

    assert result["iterations"] == 5  # system survived
    assert executor.calls == 0  # no GPU timebox burned
    assert ledger.records() == []  # zero spend, zero queries
    rows = conn.execute(
        "SELECT status, semantic_delta FROM variants WHERE task_id = ?", ("degraded_t",)
    ).fetchall()
    assert len(rows) == 5  # every iteration recorded
    assert all(r["status"] == "rejected" for r in rows)
    assert all("no valid diff" in r["semantic_delta"] for r in rows)


def test_degraded_l2_still_serves_cheap_tiers(tmp_path, monkeypatch):
    router, _ledger, _l2 = make_router(tmp_path, monkeypatch)
    out = router.route("parse", '{"screen": true}')
    assert out["tier_used"] == 2  # local L2 unaffected
    gen = router.route("generate", "make a diff")
    assert gen["error"] == "l4_unavailable" and gen["reason"] == "no_key"
