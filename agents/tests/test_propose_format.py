"""Session 7 fix tests: headerless-diff tolerance, full-file target mode,
one format-feedback re-ask (deepseek-chat's observed failure modes).

D1 (2026-09-15) additions: pre-flight syntax/contract gate, content-aware
re-ask, bounded raw-reply capture, generate max_tokens budget."""

import json

import yaml

from agents.adapter import (
    GENERATE_MAX_TOKENS,
    parse_full_file,
    parse_llm_diff,
    preflight_check,
    propose,
)
from agents.proposer import FlagSpaceProposer

TARGET = "experiments/gelu_tune/task.py"
PARENT = "import torch\n\n\ndef candidate(x):\n    inner = 0.797 * (x + 0.04 * x**3)\n    return 0.5 * x * (1.0 + torch.tanh(inner))\n"

HEADERED = (
    "```diff\ndiff --git a/experiments/gelu_tune/task.py b/experiments/gelu_tune/task.py\n"
    "--- a/experiments/gelu_tune/task.py\n+++ b/experiments/gelu_tune/task.py\n"
    "@@ -1 +1 @@\n-x = 1\n+x = 2\n```"
)
HEADERLESS = (
    "Here is the improvement:\n```diff\n"
    "--- a/experiments/gelu_tune/task.py\n+++ b/experiments/gelu_tune/task.py\n"
    "@@ -1 +1 @@\n-x = 1\n+x = 2\n```"
)
FULL_FILE = (
    "```python\nimport torch\n\n\ndef candidate(x):\n"
    "    return torch.nn.functional.gelu(x, approximate='tanh')\n```"
)


class Scripted:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.kwargs = []

    def route(self, task_type, payload, **kw):
        self.calls.append(payload)
        self.kwargs.append(kw)
        return {"response": self.responses.pop(0), "tier_used": 4}


# a syntactically broken full-file reply: `return` at module level — the
# exact exec-fail pathology observed 2026-09-14 (fragment parsed into a
# clean diff by parse_full_file, died only at container import)
SYNTAX_BROKEN = (
    "```python\nimport torch\nreturn torch.nn.functional.gelu(x, approximate='tanh')\n```"
)
# valid Python, but the rewrite dropped the harness contract (the
# kb_frontier_92 failure: whole-file Model-class rewrite, no candidate())
NO_CONTRACT = (
    "```python\nimport torch\n\n\nclass Model:\n    def forward(self, x):\n"
    "        return torch.cumsum(x, 1)\n```"
)


# --- parse_llm_diff (engine/diff mode) ---------------------------------


def test_parse_accepts_headerless_unified_diff():
    diff = parse_llm_diff(HEADERLESS)
    assert diff is not None
    assert diff.startswith(f"diff --git a/{TARGET} b/{TARGET}\n--- ")
    assert f"--- a/{TARGET}" in diff


def test_parse_still_rejects_prose_and_unfenced():
    assert parse_llm_diff("no fences here") is None
    assert parse_llm_diff("```python\nx = 1\n```") is None
    assert parse_llm_diff("```diff\n--- a/x.py\n```") is None  # no +++ line


def test_parse_headered_unchanged():
    body = HEADERED.replace("```diff\n", "").replace("\n```", "")
    assert parse_llm_diff(HEADERED) == body


# --- full-file mode (kernel targets) ------------------------------------


def test_full_file_reply_synthesizes_exact_diff():
    diff = parse_full_file(FULL_FILE, PARENT, TARGET)
    assert diff.startswith(f"diff --git a/{TARGET} b/{TARGET}")
    assert f"--- a/{TARGET}" in diff
    assert "+    return torch.nn.functional.gelu(x, approximate='tanh')" in diff
    assert "-    return 0.5 * x * (1.0 + torch.tanh(inner))" in diff


def test_full_file_unchanged_reply_is_none():
    same = "```python\n" + PARENT + "\n```"
    assert parse_full_file(same, PARENT, TARGET) is None


def test_full_file_rejects_prose():
    assert parse_full_file("sure! here you go", PARENT, TARGET) is None


# --- propose orchestration ----------------------------------------------

# NOTE: engine mode (no target_path) keeps diff semantics — the pilot path.


def test_engine_mode_accepts_diff_reply():
    router = Scripted([HEADERED])
    diff = propose(router, "x = 1\n", "", task_id="t", candidate_id="c")
    assert diff is not None and diff.startswith("diff --git")
    assert len(router.calls) == 1


def test_target_mode_full_file_first_try():
    router = Scripted([FULL_FILE])
    diff = propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert diff is not None and diff.startswith(f"diff --git a/{TARGET}")
    assert len(router.calls) == 1


def test_target_mode_handwritten_diff_rejected_then_reask():
    """Target mode accepts ONLY complete files — a diff reply (even a good
    one) triggers the re-ask, then rejects if the model persists."""
    router = Scripted([HEADERED, FULL_FILE])
    diff = propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert diff is not None  # re-ask produced a complete file
    assert len(router.calls) == 2
    assert "not usable" in router.calls[1]


def test_target_mode_two_bad_replies_return_none():
    router = Scripted([HEADERED, "prose again"])
    assert propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET) is None
    assert len(router.calls) == 2


def test_prompt_names_the_target_and_demands_full_file():
    router = Scripted([FULL_FILE])
    propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert f"ONLY modifiable file is {TARGET}" in router.calls[0]
    assert "COMPLETE new content" in router.calls[0]


# --- D1 (2026-09-15): pre-flight gate + content-aware re-ask + capture ---


def test_preflight_check_passes_valid_file():
    assert (
        preflight_check(FULL_FILE.removeprefix("```python\n").removesuffix("\n```"), PARENT) is None
    )


def test_preflight_check_flags_syntax_error_with_line():
    broken = "import torch\nreturn x\n"
    problem = preflight_check(broken, PARENT)
    assert problem is not None and "SyntaxError" in problem and "line 2" in problem


def test_preflight_check_flags_dropped_candidate_contract():
    problem = preflight_check(NO_CONTRACT.removeprefix("```python\n").removesuffix("\n```"), PARENT)
    assert problem is not None and "candidate" in problem


def test_preflight_check_never_introduces_missing_contract():
    # parent without candidate() (engine-side file): preflight must not
    # demand a contract the task never had
    assert preflight_check("x = 1\n", "y = 2\n") is None


def test_syntax_error_triggers_content_aware_reask_then_accept():
    router = Scripted([SYNTAX_BROKEN, FULL_FILE])
    diff = propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert diff is not None
    assert len(router.calls) == 2
    # the re-ask quotes the SPECIFIC error, not generic format feedback
    assert "SyntaxError" in router.calls[1]
    assert "line 2" in router.calls[1]


def test_dropped_contract_triggers_reask_quoting_contract():
    router = Scripted([NO_CONTRACT, FULL_FILE])
    diff = propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert diff is not None
    assert "candidate" in router.calls[1]


def test_persistent_syntax_failure_rejects_and_captures_raw(tmp_path):
    log = tmp_path / "proposer_failures.jsonl"
    router = Scripted([SYNTAX_BROKEN, SYNTAX_BROKEN])
    assert (
        propose(
            router,
            PARENT,
            "",
            task_id="t",
            candidate_id="c",
            target_path=TARGET,
            fail_log=log,
        )
        is None
    )
    recs = [json.loads(l) for l in log.read_text().splitlines()]
    assert len(recs) == 1
    rec = recs[0]
    assert rec["candidate_id"] == "c" and rec["task_id"] == "t"
    assert [a["stage"] for a in rec["attempts"]] == ["initial", "re-ask"]
    for a in rec["attempts"]:
        assert a["problem"] is not None and "SyntaxError" in a["problem"]
        assert "return torch.nn.functional.gelu" in a["reply_tail"]


def test_failure_capture_is_bounded_to_4k_tail(tmp_path):
    log = tmp_path / "proposer_failures.jsonl"
    huge = "x" * 50_000
    router = Scripted(["```python\n" + huge + "\n```", "no fences"])
    propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET, fail_log=log)
    rec = json.loads(log.read_text().splitlines()[0])
    tails = [len(a["reply_tail"]) for a in rec["attempts"]]
    assert all(t <= 4096 for t in tails)


def test_engine_mode_failure_also_captured_with_problem(tmp_path):
    log = tmp_path / "proposer_failures.jsonl"
    router = Scripted(["prose", "more prose"])
    assert propose(router, "x = 1\n", "", task_id="t", candidate_id="c", fail_log=log) is None
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["attempts"][0]["problem"] == "no applicable fenced diff"


def test_generate_calls_request_16k_token_budget():
    # D1: 4096-default truncation was the dominant failure mode
    # (284/361 flash generate rows hit exactly 4096 tokens_out)
    router = Scripted([FULL_FILE])
    propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert router.kwargs[0].get("max_tokens") == GENERATE_MAX_TOKENS == 16384
    # engine mode gets the same budget (its diff replies truncated too)
    router2 = Scripted([HEADERED])
    propose(router2, "x = 1\n", "", task_id="t", candidate_id="c")
    assert router2.kwargs[0].get("max_tokens") == 16384


def test_valid_first_reply_skips_reask_entirely():
    router = Scripted([FULL_FILE])
    propose(router, PARENT, "", task_id="t", candidate_id="c", target_path=TARGET)
    assert len(router.calls) == 1


# --- B2 (2026-09-15): task-aware FlagSpaceProposer ------------------------


def _pilot_proposer():
    """The proposer exactly as `ar run` builds it for the vLLM pilot."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    spec = yaml.safe_load((root / "experiments" / "spec_decode_pilot" / "task.yaml").read_text())
    return FlagSpaceProposer(
        spec, root / "experiments" / "spec_decode_pilot" / "launch_config.yaml", seed=0
    )


def test_pilot_diff_target_and_render_byte_identical():
    """B2 regression: for spec_decode_pilot the derived diff target and
    rendered key order must match the former hardcodes byte-for-byte (the
    committed 181-iteration corpus depends on this diff shape)."""
    p = _pilot_proposer()
    assert p.config_relpath == "experiments/spec_decode_pilot/launch_config.yaml"
    assert p.render(p.base) == p.base_text  # header + 3 keys, file order
    for _ in range(25):
        out = p.route("generate", "")
        cfg = out["sampled_config"]
        text = p.render(cfg)
        assert text == p.header + "".join(
            f"{k}: {cfg[k]}\n" for k in ("spec_method", "spec_tokens", "max_num_seqs")
        )
        assert f"diff --git a/{p.config_relpath} b/{p.config_relpath}" in out["response"]
        if cfg["spec_method"] == "none":
            assert cfg["spec_tokens"] == p.base["spec_tokens"]  # ignored dim


def test_proposer_targets_second_engine_task(tmp_path):
    """B2: a task dir other than spec_decode_pilot proposes against ITS
    launch_config.yaml, renders that task's own keys, and the sglang ngram
    'none' sentinel resets its steps dim (no phantom dimensions)."""
    tdir = tmp_path / "experiments" / "sglang_sched_pilot"
    tdir.mkdir(parents=True)
    lc = tdir / "launch_config.yaml"
    lc.write_text(
        "# sglang pilot base\n"
        "speculative_algorithm: none\n"
        "speculative_num_steps: 3\n"
        "schedule_policy: lpm\n"
        "chunked_prefill_size: 8192\n"
    )
    spec = {
        "search_space": {
            "speculative_algorithm": ["none", "NGRAM"],
            "speculative_num_steps": [2, 3, 4],
            "schedule_policy": ["lpm", "fcfs"],
            "chunked_prefill_size": [2048, 8192],
        }
    }
    p = FlagSpaceProposer(spec, lc, seed=1)
    assert p.config_relpath == "experiments/sglang_sched_pilot/launch_config.yaml"
    assert p.render(p.base) == p.base_text
    for _ in range(25):
        cfg = p.sample()
        assert list(cfg) == [
            "speculative_algorithm",
            "speculative_num_steps",
            "schedule_policy",
            "chunked_prefill_size",
        ]  # base order, no appended extras
        if cfg["speculative_algorithm"] == "none":
            assert cfg["speculative_num_steps"] == 3  # base value, ignored dim
