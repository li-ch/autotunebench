"""Bounded transport-level retry for the L4 API client (2026-09-15 fix).

Root cause (away-2026-09-14-overnight, "router transport-retry gap"): one
transient deepseek IncompleteRead — an http.client.HTTPException, NOT an
OSError — escaped route() and killed P6 attempt-3 / R1 invocation 1 at
iteration 13/20 (scope 4acba89c). These tests pin the policy: transient
errors retried once-or-twice with 2 s/8 s backoff, non-transient 4xx
never retried, exhausted retries surface the ORIGINAL error unchanged so
caller degradation (suspend-candidate, no ledger row) keeps working."""

import http.client
import urllib.error

import pytest

from router.ledger import Ledger
from router.route import (
    TRANSPORT_ATTEMPTS,
    TRANSPORT_BACKOFF_S,
    Router,
    _is_transient,
    post_json_with_retry,
)

CFG_DS = {
    "budgets": {"per_task_usd": {"warn": 1.20, "hard_stop": 2.40}},
    "routing": {
        "l2_model": {"endpoint": "http://stub:1/v1", "name": "stub-q4"},
        "l4_model": {"provider": "deepseek", "name": "deepseek-flash"},
    },
}


def ds_ok(_body=None):
    return {
        "choices": [{"message": {"content": '{"diff": "+ ok"}'}}],
        "usage": {"prompt_tokens": 200, "completion_tokens": 80},
    }


def make(tmp_path, l4_fn, sleep=None):
    ledger = Ledger(tmp_path / "l.jsonl")
    calls = {"l4": 0}

    def post(url, headers, body):
        calls["l4"] += 1
        return l4_fn(body)

    r = Router(CFG_DS, ledger, post=post, sleep=sleep or (lambda _s: None))
    return r, ledger, calls


# --- classification: transient vs deterministic --------------------------


def test_error_classification():
    def http_err(code):
        return urllib.error.HTTPError("url", code, "msg", None, None)

    transient = [
        http.client.IncompleteRead(b""),  # the incident's error class
        http.client.RemoteDisconnected("Remote end closed connection"),
        http.client.BadStatusLine("garbage"),
        ConnectionResetError("connection reset by peer"),
        TimeoutError("read timed out"),
        ConnectionRefusedError("refused"),
        urllib.error.URLError("name resolution failed"),
        http_err(500),
        http_err(503),
        http_err(429),  # rate limit: the one retryable 4xx
    ]
    for e in transient:
        assert _is_transient(e), f"{type(e).__name__} must be retryable"
    for e in [http_err(400), http_err(401), http_err(404), http_err(422), ValueError("not json")]:
        assert not _is_transient(e), f"{type(e).__name__} must NOT be retryable"


# --- required scenario 1: one IncompleteRead, then success ---------------


def test_incomplete_read_once_then_succeeds_after_exactly_one_retry(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    sleeps: list[float] = []

    state = {"n": 0}

    def flaky(_body):
        state["n"] += 1
        if state["n"] == 1:  # first L4 attempt: truncated chunked body
            raise http.client.IncompleteRead(b"partial")
        return ds_ok()

    r, ledger, calls = make(tmp_path, flaky, sleep=sleeps.append)
    out = r.route("semantic_delta", "describe", candidate_id="c", task_id="t")
    assert out["tier_used"] == 4 and out["response"] == '{"diff": "+ ok"}'
    assert calls["l4"] == 2  # exactly one retry
    assert sleeps == [TRANSPORT_BACKOFF_S[0]]  # one 2 s backoff before it
    assert len(ledger.records()) == 1  # only the successful call charged
    line = capsys.readouterr().err  # the retry is visible to ledger/audit
    assert "transport retry" in line and "model=deepseek-flash" in line
    assert "attempt=1" in line and "error=IncompleteRead" in line
    assert "backoff=2s" in line


# --- required scenario 2: 4xx is never retried ---------------------------


def test_http_4xx_no_retry_no_charge(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-bad")
    sleeps: list[float] = []

    def unauthorized(_body):
        raise urllib.error.HTTPError("url", 401, "Unauthorized", None, None)

    r, ledger, calls = make(tmp_path, unauthorized, sleep=sleeps.append)
    out = r.route("generate", "make a diff", candidate_id="c", task_id="t")
    assert out["error"] == "l4_unavailable" and out["reason"] == "http_401"
    assert calls["l4"] == 1  # deterministic failure: zero retries
    assert sleeps == []
    assert ledger.records() == []  # budget untouched


# --- required scenario 3: exhausted retries surface the original error ---


def test_exhausted_retries_reraise_original_exception():
    sentinel = http.client.IncompleteRead(b"")
    n = {"calls": 0}
    sleeps: list[float] = []

    def always_incomplete(_url, _headers, _body):
        n["calls"] += 1
        raise sentinel

    with pytest.raises(http.client.IncompleteRead) as exc_info:
        post_json_with_retry(
            always_incomplete,
            "https://api.deepseek.com/x",
            {},
            {},
            model="deepseek-flash",
            sleep=sleeps.append,
        )
    assert exc_info.value is sentinel  # original error, unchanged — not wrapped
    assert n["calls"] == TRANSPORT_ATTEMPTS  # bounded: 3 attempts, no more
    assert sleeps == list(TRANSPORT_BACKOFF_S)  # 2 s, 8 s


def test_exhausted_transient_failure_degrades_to_l4_unavailable(tmp_path, monkeypatch, capsys):
    """Router-level contract: retries exhausted -> l4_unavailable, one log
    line per retry, zero ledger rows — callers suspend instead of crashing
    (the P6/R1 failure mode)."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    sleeps: list[float] = []

    def dead(_body):
        raise http.client.IncompleteRead(b"")

    r, ledger, calls = make(tmp_path, dead, sleep=sleeps.append)
    out = r.route("generate", "make a diff", candidate_id="c", task_id="t")
    assert out["error"] == "l4_unavailable" and out["reason"] == "api_failure"
    assert calls["l4"] == TRANSPORT_ATTEMPTS
    assert sleeps == [2.0, 8.0]
    assert ledger.records() == []
    err = capsys.readouterr().err  # every retry logged (2 retries -> 2 lines)
    assert err.count("transport retry") == TRANSPORT_ATTEMPTS - 1


def test_every_retry_logs_one_line(capsys):
    lines: list[str] = []
    state = {"n": 0}

    def flaky(_url, _headers, _body):
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionResetError("reset")
        return {"ok": True}

    out = post_json_with_retry(
        flaky,
        "https://api.deepseek.com/x",
        {},
        {"model": "deepseek-v4-pro"},
        model="deepseek-v4-pro",
        sleep=lambda _s: None,
        log=lines.append,
    )
    assert out == {"ok": True}
    assert lines == [
        "transport retry model=deepseek-v4-pro attempt=1 error=ConnectionResetError backoff=2s",
        "transport retry model=deepseek-v4-pro attempt=2 error=ConnectionResetError backoff=8s",
    ]
    capsys.readouterr()  # drain (nothing printed: log was injected)


def test_5xx_exhaustion_reports_http_code(tmp_path, monkeypatch):
    """A 5xx that never clears is retried to the bound, then reported by
    status — the audit trail distinguishes server outage from network loss."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    def dead(_body):
        raise urllib.error.HTTPError("url", 503, "Service Unavailable", None, None)

    r, ledger, calls = make(tmp_path, dead)
    out = r.route("generate", "make a diff", candidate_id="c", task_id="t")
    assert out["error"] == "l4_unavailable" and out["reason"] == "http_503"
    assert calls["l4"] == TRANSPORT_ATTEMPTS  # 5xx IS transient: retried
    assert ledger.records() == []
