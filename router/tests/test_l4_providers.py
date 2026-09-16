"""Task 4.3a/7 tests: provider-generic L4 (anthropic + deepseek)."""

from router.ledger import Ledger
from router.route import L4_PROVIDERS, Router, load_l4_key

CFG_DS = {
    "budgets": {"per_task_usd": {"warn": 1.20, "hard_stop": 2.40}},
    "routing": {
        "l2_model": {"endpoint": "http://stub:1/v1", "name": "stub-q4"},
        "l4_model": {"provider": "deepseek", "name": "deepseek-chat"},
    },
}
CFG_AN = {
    "budgets": {"per_task_usd": {"warn": 1.20, "hard_stop": 2.40}},
    "routing": {
        "l2_model": {"endpoint": "http://stub:1/v1", "name": "stub-q4"},
        "l4_model": {"provider": "anthropic", "name": "stub-claude"},
    },
}


def ds_ok(_body=None):
    return {
        "choices": [{"message": {"content": '{"diff": "+ ok"}'}}],
        "usage": {"prompt_tokens": 200, "completion_tokens": 80},
    }


def make(tmp_path, cfg, l4_fn, key_root=None):
    ledger = Ledger(tmp_path / "l.jsonl")
    seen = {}

    def post(url, headers, body):
        seen["url"], seen["headers"] = url, headers
        return l4_fn(body)

    r = Router(cfg, ledger, post=post, sleep=lambda _s: None, key_root=key_root)
    return r, ledger, seen


def test_deepseek_request_shape_and_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    r, ledger, seen = make(tmp_path, CFG_DS, ds_ok)
    out = r.route("generate", "make a diff", candidate_id="c", task_id="t")
    assert out["tier_used"] == 4
    assert seen["url"] == L4_PROVIDERS["deepseek"]["url"]
    assert seen["headers"]["Authorization"] == "Bearer sk-test"
    row = ledger.records()[0]
    assert row["tokens_in"] == 200 and row["tokens_out"] == 80
    assert abs(row["cost_usd"] - (200 * 0.27 + 80 * 1.10) / 1e6) < 1e-9


def test_deepseek_key_falls_back_to_provider_file(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / "deepseek_key").write_text("sk-from-file\n")
    assert load_l4_key("deepseek", tmp_path) == "sk-from-file"
    r, _ledger, seen = make(tmp_path, CFG_DS, ds_ok, key_root=tmp_path)
    out = r.route("generate", "x", candidate_id="c", task_id="t")
    assert out["tier_used"] == 4
    assert seen["headers"]["Authorization"] == "Bearer sk-from-file"


def test_deepseek_reasoning_content_mirrored_on_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    def thinking(_body):
        return {
            "choices": [{"message": {"content": "", "reasoning_content": '{"ok": 1}'}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    r, _l, _seen = make(tmp_path, CFG_DS, thinking)
    out = r.route("semantic_delta", "describe", candidate_id="c", task_id="t")
    assert out["response"] == '{"ok": 1}'


def test_env_key_beats_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    (tmp_path / "deepseek_key").write_text("sk-file")
    assert load_l4_key("deepseek", tmp_path) == "sk-env"


def test_missing_key_reports_no_key(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    r, ledger, _seen = make(tmp_path, CFG_DS, ds_ok, key_root=tmp_path)
    out = r.route("generate", "x")
    assert out["error"] == "l4_unavailable" and out["reason"] == "no_key"
    assert ledger.records() == []


def test_anthropic_branch_still_works(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    r, ledger, seen = make(
        tmp_path,
        CFG_AN,
        lambda _b: {
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )
    out = r.route("generate", "x", candidate_id="c", task_id="t")
    assert out["response"] == "ok"
    assert seen["headers"]["x-api-key"] == "k"
    assert ledger.records()[0]["tokens_in"] == 10


def test_unknown_provider_is_reported(tmp_path, monkeypatch):
    cfg = {
        "budgets": {},
        "routing": {"l2_model": {}, "l4_model": {"provider": "openai", "name": "x"}},
    }
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    r, _l, _seen = make(tmp_path, cfg, lambda _b: {})
    out = r.route("generate", "x")
    assert out["error"] == "l4_unavailable"
    assert out["reason"] == "unknown_provider:openai"


# --- D1 (2026-09-15): proposer-model knob + per-model ledger rates ------


def test_ar_l4_model_env_overrides_config_model(tmp_path, monkeypatch):
    """AR_L4_MODEL selects the model without editing config; unset means
    the config value (default behavior unchanged)."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    seen_bodies = []

    def post(_url, _headers, body):
        seen_bodies.append(body)
        return ds_ok()

    r = Router(CFG_DS, Ledger(tmp_path / "l.jsonl"), post=post, sleep=lambda _s: None)
    r.route("generate", "x", candidate_id="c", task_id="t")
    assert seen_bodies[0]["model"] == "deepseek-chat"  # from config

    monkeypatch.setenv("AR_L4_MODEL", "deepseek-v4-pro")
    r.route("generate", "x", candidate_id="c2", task_id="t")
    assert seen_bodies[1]["model"] == "deepseek-v4-pro"  # from env knob


def test_per_model_rates_override_provider_floor(tmp_path, monkeypatch):
    """A pricier model must not ride the cheap provider floor: ledger cost
    uses L4_MODEL_RATES[(provider, model)] when present."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("AR_L4_MODEL", "deepseek-v4-pro")
    ledger = Ledger(tmp_path / "l.jsonl")
    r = Router(CFG_DS, ledger, post=lambda _u, _h, _b: ds_ok(), sleep=lambda _s: None)
    r.route("generate", "x", candidate_id="c", task_id="t")
    row = ledger.records()[0]
    assert row["model"] == "deepseek-v4-pro"
    # peak rates (1.32, 3.96) $/1M — NOT the (0.27, 1.10) provider floor
    # (ledger rounds to 6dp, hence the 1e-6 tolerance)
    assert abs(row["cost_usd"] - (200 * 1.32 + 80 * 3.96) / 1e6) < 1e-6


def test_unknown_model_keeps_provider_rates(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("AR_L4_MODEL", "deepseek-unknown-tier")
    ledger = Ledger(tmp_path / "l.jsonl")
    r = Router(CFG_DS, ledger, post=lambda _u, _h, _b: ds_ok(), sleep=lambda _s: None)
    r.route("generate", "x", candidate_id="c", task_id="t")
    row = ledger.records()[0]
    assert abs(row["cost_usd"] - (200 * 0.27 + 80 * 1.10) / 1e6) < 1e-9
