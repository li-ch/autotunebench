# L2 local-model deployment (LM Studio) — the operational doc

Status: live since 2026-09-11 (owner decision D2, 2026-09-14: LM Studio is
the permanent spec-level L2 — the phased plan's Ollama deploy text is
superseded). This doc covers bring-up, the known failure modes with their
mitigations, and the degraded-mode contract.

## Where it runs

On the **orchestration Mac only** (`m5-max`, local_llm_mem_gb: 32 in
`config/autoresearch.yaml`). Never on the Spark boxes — they are
execution nodes and the boxes must not depend on Mac-side model serving
during benchmarks.

## Bring-up

```sh
lms server start                              # OpenAI-compatible :8080/v1
lms load qwen3.6-35b-a3b --context-length 32768
```

- `--context-length 32768` is load-bearing: the default context chokes
  on OpenEvolve-sized prompts (protocol-notes 2026-09-11).
- `qwen3.6-35b-a3b` = MoE, 3B active params, 30.65 GB — inside the
  ≤32 GB L2 budget. ~35–50 tok/s decode.
- config: `config/router.yaml` `routing.l2_model`
  (`endpoint: http://localhost:8080/v1`).

## Known failure modes and mitigations

| Mode | Evidence | Mitigation (where) |
|---|---|---|
| Empty `content` when the model exhausts `max_tokens` thinking; answer lands in `reasoning_content` | protocol-notes 2026-09-11; P6 | Router mirrors the OpenEvolve fork's `reasoning_content` fallback (`router/route.py::_read_l2_text`); ~10% residual empties absorbed by the ≤2-retry loop |
| Endpoint contention when two loops share the Mac (P6: 3/10 tier-2 calls hit the 120 s transport timeout) | P6 router-l2 report | One transport retry before L4 escalation (owner decision D3, `router/route.py::_call_l2`); don't run two concurrent LLM-driving loops on this Mac |
| Invalid JSON (~12%) | spec table 5-1 | ≤2 cheap retries, then escalate parse/screen/repair to L4; generation tasks never touch L2 |

## Stronger local tiers (not enabled)

`gpt-oss-120b` and `qwen3.5-122b` are resident on the Mac. The ratified
L2 is the single local tier; if Phase 4's live loop shows L2 quality
blocking progress (format-fail ×2 escalations dominating), a local
mid-tier between L2 and L4 is the designated expansion point (owner
decision D1 sub-choice, not adopted).

## Degraded mode (L4/L5 down)

With the API key absent or the API unreachable, `route("generate")`
returns `l4_unavailable` after bounded backoff (1s→2s→4s→8s→16s, 5
attempts) — the caller suspends the candidate and **no ledger row is
written** (budget untouched). The search loop survives: iterations are
recorded as rejected (no valid diff), the executor is never invoked, and
no GPU timebox is consumed. L2 keeps serving parse/screen/repair
throughout. Acceptance test: `router/tests/test_degraded.py` (spec C5
verbatim: 5 iterations with the API network pulled).
