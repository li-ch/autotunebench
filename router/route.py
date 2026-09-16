"""C5 full router: L0-L5 per spec table 5-1 (Task 4.3a, session 5).

  L0 compile      — local script, no LLM   (fail -> EFA repair at L2)
  L1 correctness  — local multi-shape check (fail -> EFA repair at L2)
  L2 parse/screen/repair — local model (format-fail x2 -> L4)
  L3 bench        — harness + roofline, C3/C4, no LLM
  L4 generate/attribute/semantic_delta — paid API, only past L1
  L5 arbiter      — same strong model via router/arbiter.py (tier-5 ledger)

L0/L1/L3 are deterministic layers dispatched to injected local handlers
(free, seconds-level): they bypass the budget gate — hard stops guard
LLM spend only — and append no ledger rows (the ledger counts LLM calls).
Budget hard-stops are checked BEFORE any LLM call: return
{"error": "budget_exhausted"} and leave the ledger untouched. L4 calls
retry transient transport errors at the transport level (connection
resets/timeouts, IncompleteRead-class chunked failures, HTTP 5xx/429):
max 3 attempts, 2 s then 8 s backoff, one stderr line per retry; a
non-transient 4xx (auth/validation) is never retried. Still failing, the
call returns l4_unavailable and the caller suspends the candidate — the
ledger (budget) stays untouched.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# spec table 5-1: task_type -> tier
TASK_TIERS = {
    "compile": 0,
    "correctness": 1,
    "parse": 2,
    "screen": 2,
    "repair": 2,
    "bench": 3,
    "generate": 4,
    "attribute": 4,
    "semantic_delta": 4,
    "arbiter": 5,
}
LOCAL_TYPES = {"compile", "correctness", "bench"}
L2_ONLY_TYPES = {"parse", "screen", "repair"}
L4_ONLY_TYPES = {"generate", "attribute", "semantic_delta"}

# deterministic-layer failures that route to an EFA repair (spec table 5-1:
# "编译失败 -> EFA（L2）", correctness likewise)
EFA_ESCALATION = {"compile": "repair", "correctness": "repair"}

# Bounded transport-level retry (2026-09-15): one transient deepseek
# IncompleteRead killed a 20-iteration run at iteration 13 (away-program
# P6/R1, scope 4acba89c) — the old outer loop caught only OSError, and
# http.client.HTTPException (IncompleteRead et al.) escaped route()
# entirely, crashing the invocation. Transient-only, at OUR layer: the
# vendor agents/vendor/openevolve/openevolve/llm/openai.py is owner-owned
# and is not on this path anyway (the router posts via _http_post_json).
# L4 calls are single-shot POSTs, so a failed attempt is always safe to
# re-issue — no partially consumed stream ever reaches this layer.
TRANSPORT_ATTEMPTS = 3  # 1 try + 2 retries
TRANSPORT_BACKOFF_S = (2.0, 8.0)

# L4 providers: endpoint + key env + $/1M-token rates (warn-level accuracy
# is enough — ledger cost is a budget guard, not billing)
L4_PROVIDERS = {
    "anthropic": {
        "url": "https://api.anthropic.com/v1/messages",
        "key_env": "ANTHROPIC_API_KEY",
        "rates": (3.0, 15.0),
    },
    "deepseek": {  # OpenAI-compatible; the spec's "Flash 档" price class
        "url": "https://api.deepseek.com/v1/chat/completions",
        "key_env": "DEEPSEEK_API_KEY",
        "rates": (0.27, 1.10),
    },
}
RATES = {"l2": (0.0, 0.0)}

# Per-model rate overrides ($/1M tokens, (in, out)): a pricier model must
# not silently ride its provider's floor rates — the ledger is a budget
# guard, so underestimating a strong model's cost is the dangerous
# direction. Unknown models keep the provider rates (documented ceiling
# policy for this provider). D1 (2026-09-15): populated for the
# deepseek-flash vs deepseek-v4-pro comparison; env AR_L4_MODEL selects
# the model without editing config (defaults to config behavior).
L4_MODEL_RATES: dict[tuple[str, str], tuple[float, float]] = {
    # deepseek official pricing $/1M tokens (api-docs.deepseek.com,
    # verified 2026-09-15): PEAK-hour cache-miss input / output — the
    # conservative basis for a budget guard (off-peak is 50%; cache-hit
    # input is far cheaper). See D1_report.md for the full table.
    ("deepseek", "deepseek-flash"): (0.30, 1.20),
    ("deepseek", "deepseek-v4-pro"): (1.32, 3.96),
}


def load_l4_key(provider: str, key_root=None) -> str | None:
    """L4 key: provider env var first, then <key_root>/<provider>_key file
    (owner-supplied, gitignored). Never logged, never in config."""
    env = os.environ.get(L4_PROVIDERS[provider]["key_env"])
    if env:
        return env
    key_file = (key_root or Path.cwd()) / f"{provider}_key"
    return key_file.read_text().strip() if key_file.exists() else None


def _http_post_json(url: str, headers: dict, body: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _is_transient(e: BaseException) -> bool:
    """True only for transport failures worth retrying: connection resets /
    read timeouts / refused-connections (OSError family: ConnectionResetError,
    TimeoutError, ConnectionRefusedError, URLError-wrapped socket errors),
    truncated or broken chunked reads (http.client.HTTPException:
    IncompleteRead, RemoteDisconnected, BadStatusLine, ...), and HTTP
    5xx / 429. A 4xx (auth, validation, bad request) is deterministic —
    retrying it only burns budget."""
    if isinstance(e, urllib.error.HTTPError):  # subclass of URLError: check first
        return e.code >= 500 or e.code == 429
    return isinstance(e, (urllib.error.URLError, http.client.HTTPException, OSError))


def _retry_log(line: str) -> None:
    print(f"[router] {line}", file=sys.stderr, flush=True)


def post_json_with_retry(
    post,
    url: str,
    headers: dict,
    body: dict,
    *,
    model: str,
    sleep=time.sleep,
    log=_retry_log,
    attempts: int = TRANSPORT_ATTEMPTS,
    backoff_s: tuple[float, ...] = TRANSPORT_BACKOFF_S,
) -> dict:
    """Single-shot JSON POST with bounded transient-only retry. Non-transient
    errors and exhausted retries re-raise the ORIGINAL exception unchanged,
    so caller degradation paths see exactly what failed. One log line per
    retry (model, attempt, error class, backoff) so ledger/audit can see
    every re-issue."""
    for attempt in range(1, attempts + 1):
        try:
            return post(url, headers, body)
        except Exception as e:
            if attempt == attempts or not _is_transient(e):
                raise
            delay = backoff_s[min(attempt - 1, len(backoff_s) - 1)]
            log(
                f"transport retry model={model} attempt={attempt} "
                f"error={type(e).__name__} backoff={delay:g}s"
            )
            sleep(delay)


def _looks_valid(text: str) -> bool:
    """Router-level validity floor: parseable JSON (null counts as invalid)."""
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return False
    return obj is not None


class Router:
    def __init__(
        self,
        cfg: dict,
        ledger,
        post=_http_post_json,
        local_handlers: dict | None = None,
        sleep=time.sleep,
        key_root=None,
    ):
        self.cfg = cfg
        self.ledger = ledger
        self._post = post
        # L0/L1/L3 deterministic handlers: {task_type: callable(payload) -> dict}
        self.local_handlers = local_handlers or {}
        self._sleep = sleep
        # where <provider>_key fallback files live (repo root in production)
        self._key_root = key_root

    def _budget_gate(self, task_id: str, candidate_id: str) -> dict | None:
        hit = self.ledger.exceeds(self.cfg["budgets"], task_id=task_id, candidate_id=candidate_id)
        if hit:
            return {
                "error": "budget_exhausted",
                "budget": hit,
                "response": None,
                "tier_used": 0,
                "cost_usd": 0.0,
            }
        return None

    def _run_local(self, task_type: str, tier: int, payload: str, max_tier: int) -> dict:
        if max_tier < tier:
            return {"error": "tier_unavailable", "response": None, "tier_used": 0, "cost_usd": 0.0}
        handler = self.local_handlers.get(task_type)
        if handler is None:
            return {
                "error": "local_handler_missing",
                "response": None,
                "tier_used": tier,
                "cost_usd": 0.0,
            }
        result = handler(payload) or {}
        out = {"response": result, "tier_used": tier, "cost_usd": 0.0}
        if not result.get("ok", True) and (escalation := EFA_ESCALATION.get(task_type)):
            out["escalate_to"] = escalation
        return out

    def _read_l2_text(self, r: dict) -> str:
        """content first; mirror the openai.py fork's reasoning_content
        fallback when content is empty (thinking-exhausts-budget defense —
        more relevant now that L2 calls carry max_tokens)."""
        try:
            msg = r["choices"][0]["message"]
        except (KeyError, IndexError):
            return ""
        return msg.get("content") or msg.get("reasoning_content") or ""

    def _call_l2(self, task_type: str, payload: str) -> str | None:
        m = self.cfg["routing"]["l2_model"]
        transport_retries = 0
        for _attempt in range(3):  # <=2 retries on invalid output
            try:
                r = self._post(
                    f"{m['endpoint']}/chat/completions",
                    {},
                    {
                        "model": m["name"],
                        "max_tokens": 4096,
                        "messages": [{"role": "user", "content": payload}],
                        "temperature": 0.2,
                    },
                )
                text = self._read_l2_text(r)
            except (KeyError, ValueError, IndexError):
                return None  # malformed response -> escalate
            except OSError:
                # timeout / connection refused: retry once before escalating
                # (2026-09-14 owner decision D3 — contention on the shared
                # local endpoint used to fail open to paid L4 immediately)
                transport_retries += 1
                if transport_retries > 1:
                    return None
                continue
            if _looks_valid(text):
                return text
        return None

    def _call_l4(
        self, task_type: str, payload: str, tier: int = 4, max_tokens: int = 4096
    ) -> tuple[str | None, str | None]:
        """Returns (text, None) or (None, reason). Never raises: transient
        transport errors are retried at the transport level (3 attempts,
        2 s/8 s backoff); still failing — or any deterministic HTTP 4xx —
        the call reports api_failure / http_<code> / bad_response so the
        caller suspends the candidate; no ledger row is written on failure.
        tier=5 is the arbiter's use of the same strong model (spec 5-1)."""
        m = self.cfg["routing"]["l4_model"]
        provider = m.get("provider", "anthropic")
        if provider not in L4_PROVIDERS:
            return None, f"unknown_provider:{provider}"
        prov = L4_PROVIDERS[provider]
        # D1 proposer-model knob: env override (comparison runs, ad-hoc
        # stronger-model trials) over the config default — ledger rows and
        # pricing always record the model actually called.
        model = os.environ.get("AR_L4_MODEL") or m["name"]
        rates = L4_MODEL_RATES.get((provider, model), prov["rates"])
        key = load_l4_key(provider, self._key_root)
        if not key:
            return None, "no_key"
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": payload}],
        }
        if provider == "anthropic":
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            extract = lambda r: "".join(b.get("text", "") for b in r.get("content", []))
            usage = lambda r: (
                r.get("usage", {}).get("input_tokens", 0),
                r.get("usage", {}).get("output_tokens", 0),
            )
        else:  # OpenAI-compatible (deepseek): Bearer auth, chat-completions
            headers = {"Authorization": f"Bearer {key}"}
            extract = lambda r: self._read_l2_text(r)
            usage = lambda r: (
                r.get("usage", {}).get("prompt_tokens", 0),
                r.get("usage", {}).get("completion_tokens", 0),
            )
        try:
            r = post_json_with_retry(
                self._post, prov["url"], headers, body, model=model, sleep=self._sleep
            )
        except urllib.error.HTTPError as e:
            # deterministic HTTP status (non-transient 4xx, or 5xx/429 that
            # already exhausted its transport retries): never re-issued here
            return None, f"http_{e.code}"
        except (OSError, http.client.HTTPException):
            # transient — bounded transport retries exhausted
            return None, "api_failure"
        except ValueError:
            # 200 with an unparseable body: deterministic, not retryable
            return None, "bad_response"
        tokens_in, tokens_out = usage(r)
        cost = (tokens_in * rates[0] + tokens_out * rates[1]) / 1e6
        self.ledger.append(
            candidate_id=self._cid,
            task_type=task_type,
            tier=tier,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            task_id=self._tid,
        )
        return extract(r), None

    def route(
        self,
        task_type: str,
        payload: str,
        max_tier: int = 4,
        *,
        candidate_id: str = "adhoc",
        task_id: str = "adhoc",
        max_tokens: int = 4096,
    ) -> dict:
        self._cid, self._tid = candidate_id, task_id

        tier = TASK_TIERS.get(task_type)
        if tier is None:
            raise ValueError(f"unknown task_type {task_type!r}")

        if task_type in LOCAL_TYPES:  # free deterministic layers: no budget gate
            return self._run_local(task_type, tier, payload, max_tier)

        gated = self._budget_gate(task_id, candidate_id)
        if gated:
            return gated

        if task_type == "arbiter":
            # L5: same strong API model as L4, ledger tier 5, query-cap counted
            if max_tier < 5:
                return {
                    "error": "tier_unavailable",
                    "response": None,
                    "tier_used": 0,
                    "cost_usd": 0.0,
                }
            text, reason = self._call_l4(task_type, payload, tier=5, max_tokens=max_tokens)
            if text is None:
                return {
                    "error": "l4_unavailable",
                    "reason": reason,
                    "response": None,
                    "tier_used": 0,
                    "cost_usd": 0.0,
                }
            return {"response": text, "tier_used": 5, "cost_usd": None}

        if task_type in L4_ONLY_TYPES and max_tier < 4:
            return {"error": "tier_unavailable", "response": None, "tier_used": 0, "cost_usd": 0.0}

        if task_type in L2_ONLY_TYPES and max_tier >= 2:
            text = self._call_l2(task_type, payload)
            if text is not None:
                self.ledger.append(
                    candidate_id=candidate_id,
                    task_id=task_id,
                    task_type=task_type,
                    tier=2,
                    model=self.cfg["routing"]["l2_model"]["name"],
                    tokens_in=len(payload) // 4,
                    tokens_out=len(text) // 4,
                    cost_usd=0.0,
                )
                return {"response": text, "tier_used": 2, "cost_usd": 0.0}

        text, reason = self._call_l4(
            task_type, payload, max_tokens=max_tokens
        )  # escalate / L4-only
        if text is None:
            return {
                "error": "l4_unavailable",
                "reason": reason,
                "response": None,
                "tier_used": 0,
                "cost_usd": 0.0,
            }
        return {"response": text, "tier_used": 4, "cost_usd": None}
