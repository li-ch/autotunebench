"""C1 agent skeleton: adapter utilities + greedy diff-based search loop.

The OpenEvolve fork lives at agents/vendor/openevolve (git subtree, pinned).
This module implements the spec's C1 interface on top of it:
  propose(parent, asi) -> diff    ratchet_compare(new, best) -> bool
  efa_fix(failed, stderr) -> diff checkpoint() every 10 iterations
Greedy tier: single island, pure-exploit hill climbing + EFA (spec C1).
"""

from __future__ import annotations

import difflib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

BIN_ORDER = {"<1.0": 0, ">=1.0": 1, ">=1.05": 2, ">=1.2": 3, ">=1.5": 4}

FENCE_RE = re.compile(r"```(?:diff)?\s*\n(.*?)```", re.DOTALL)

# D1 (owner decision 2026-09-15): the live loop's generate calls rode the
# router's 4096 default — 284/361 deepseek-flash ledger rows hit exactly
# 4096 tokens_out (truncated mid-fence), and the L1 pipeline measured
# 157/159 replies truncated at 4K. 16K is the working codegen budget for
# this model family; the pre-flight gate below catches what still slips
# through (fragments, dropped imports, dropped contract).
GENERATE_MAX_TOKENS = 16384
# D1 bounded raw-reply capture: last 4 KiB per failing attempt.
FAILURE_REPLY_TAIL_BYTES = 4096


def ratchet_compare(score_bin_new: str, score_bin_best: str) -> bool:
    """Keep/discard: committed sequence is monotonically non-decreasing."""
    return BIN_ORDER[score_bin_new] >= BIN_ORDER[score_bin_best]


def parse_llm_diff(text: str) -> str | None:
    """Extract a fenced unified diff; None if absent or unfenced.

    Tolerates headerless diffs (no ``diff --git`` line — deepseek-chat's
    habit): the git header is synthesized from the ``+++ b/<path>`` line.
    """
    m = FENCE_RE.search(text)
    if not m:
        return None
    diff = m.group(1).strip()
    if diff.startswith("diff --git"):
        return diff
    if diff.startswith("--- "):
        plus = next((l for l in diff.splitlines() if l.startswith("+++ ")), None)
        if plus is None:
            return None
        path = plus[4:].split("\t")[0].strip()
        path = path.removeprefix("b/")
        if not path:
            return None
        return f"diff --git a/{path} b/{path}\n{diff}"
    return None


def _generation_prompt(parent_content: str, asi_context: str, target_path: str | None) -> str:
    if target_path:
        shape = (
            f"The ONLY modifiable file is {target_path} (its current content "
            f"is below). Reply with ONE fenced ```python block containing "
            f"the COMPLETE new content of {target_path} — full file, not a "
            f"diff, no prose. The fenced block must be the entire file: "
            f"keep every import statement, keep module-level structure, "
            f"keep the `candidate` entry point, and make it syntactically "
            f"valid Python. Do not define or import a reference."
        )
    else:
        shape = "Reply with ONE fenced ```diff block (unified diff, git-style)."
    return (
        f"Improve this program. Current best"
        f" ({target_path or 'program'}):\n{parent_content}\n\n"
        f"Evaluator feedback:\n{asi_context}\n\n{shape}"
    )


def _fence_content(text: str, tag: str) -> str | None:
    m = re.search(rf"```{tag}\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else None


def preflight_check(new_content: str, parent_content: str) -> str | None:
    """D1 local pre-flight: validate a proposed full-file rewrite BEFORE the
    iteration burns a GPU round-trip (2026-09-14: fragments parsed into
    clean-looking diffs by parse_full_file and died only at container
    import — 27 exec-fails across P2 ranks 2–5). Returns None when
    acceptable, else a one-line problem string that the content-aware
    re-ask quotes verbatim."""
    try:
        # compile(), not bare ast.parse: py3.12's ast.parse accepts
        # symbol-table violations like `return` outside a function (a
        # observed fragment mode) — compile() raises them as SyntaxError
        compile(new_content, "<candidate>", "exec")
    except SyntaxError as e:
        return f"SyntaxError at line {e.lineno}: {e.msg}"
    except ValueError as e:  # null bytes / encoding garbage
        return f"ValueError: {e}"
    # harness contract (harness/kernel_bench.py imports mod.candidate): a
    # rewrite that drops the parent's entry point cannot be scored. Only
    # required when the parent itself had it — never introduce a contract
    # the task did not have.
    if "def candidate" in parent_content and "def candidate" not in new_content:
        return "the file no longer defines `def candidate(...)` (the harness contract)"
    return None


def parse_full_file(text: str, parent_content: str, target_path: str) -> str | None:
    """Full-file reply -> machine-exact unified diff (difflib): the diff
    applies with zero fuzzy context. LLM hand-written diffs drift
    (2026-09-14 gelu_tune: 'patch does not apply' on every one);
    synthesized ones cannot. Identical content -> None (no-op)."""
    new = _fence_content(text, "python") or _fence_content(text, "")
    if not new or new == parent_content.strip():
        return None
    body = "\n".join(
        difflib.unified_diff(
            parent_content.splitlines(),
            new.splitlines(),
            fromfile=f"a/{target_path}",
            tofile=f"b/{target_path}",
            lineterm="",
        )
    )
    if not body:
        return None
    return f"diff --git a/{target_path} b/{target_path}\n{body}\n"


def _log_proposer_failure(
    fail_log, *, task_id: str, candidate_id: str, attempts: list[tuple[str, str | None, str | None]]
) -> None:
    """D1 observability: raw proposer replies were never persisted, so the
    2026-09-14 malformation storm (36/40 P2, 7/10 rank 1, 12/20 P6 R1) was
    classifiable only from downstream symptoms. One JSONL record per failed
    proposal: stage, the specific parse/preflight problem, and the LAST
    4 KiB of each failing raw reply."""
    if not fail_log:
        return
    rec = {
        "ts": datetime.now(UTC).isoformat(),
        "task_id": task_id,
        "candidate_id": candidate_id,
        "attempts": [
            {
                "stage": stage,
                "problem": problem,
                "reply_tail": (reply or "")[-FAILURE_REPLY_TAIL_BYTES:],
            }
            for stage, problem, reply in attempts
        ],
    }
    p = Path(fail_log)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def propose(
    router,
    parent_content: str,
    asi_context: str,
    *,
    task_id: str,
    candidate_id: str,
    target_path: str | None = None,
    fail_log=None,
) -> str | None:
    # B1 (2026-09-15): a proposer exposing `propose_mutation` replaces the
    # LLM at this boundary (the seeded random-mutation control arm,
    # agents/random_proposer.py). One shot — no re-ask: the mutation is a
    # deterministic function of the seed, so re-asking changes nothing. The
    # output runs through the SAME full-file pipeline as an LLM reply (D1
    # pre-flight + machine-exact diff synthesis); a no-site transformation
    # or a pre-flight failure is rejected like any malformed proposal and
    # counts against the budget — the honest cost of a dumb proposer.
    mutate = getattr(router, "propose_mutation", None)
    if callable(mutate):
        new, reason = mutate(
            parent_content, target_path, candidate_id=candidate_id, task_id=task_id
        )
        if new is None or new == parent_content.strip():
            _log_proposer_failure(
                fail_log,
                task_id=task_id,
                candidate_id=candidate_id,
                attempts=[("random", reason or "no usable mutation", None)],
            )
            return None
        problem = preflight_check(new, parent_content)
        if problem is not None:
            _log_proposer_failure(
                fail_log,
                task_id=task_id,
                candidate_id=candidate_id,
                attempts=[("random", problem, new)],
            )
            return None
        return parse_full_file(f"```python\n{new}\n```", parent_content, target_path)

    prompt = _generation_prompt(parent_content, asi_context, target_path)

    def _attempt(text: str | None) -> tuple[str | None, str | None]:
        """-> (diff, problem): exactly one of them is None on failure paths."""
        if text is None:
            return None, "empty L4 response"
        if target_path:
            # full-file mode ONLY: hand-written LLM diffs drift and fail at
            # git-apply (2026-09-14 gelu_tune runs 1-3); the re-ask demands
            # the complete file, and a persistent diff reply rejects visibly.
            # D1: pre-flight (syntax + contract) BEFORE synthesizing the
            # diff — a fragment that parses into a diff must never reach
            # the GPU round-trip again.
            new = _fence_content(text, "python") or _fence_content(text, "")
            if not new or new == parent_content.strip():
                return None, "no complete fenced python file in the reply"
            problem = preflight_check(new, parent_content)
            if problem:
                return None, problem
            return parse_full_file(text, parent_content, target_path), None
        diff = parse_llm_diff(text)
        return diff, (None if diff is not None else "no applicable fenced diff")

    out = router.route(
        "generate",
        prompt,
        candidate_id=candidate_id,
        task_id=task_id,
        max_tokens=GENERATE_MAX_TOKENS,
    )
    diff, problem = _attempt(out.get("response"))
    if diff is not None:
        return diff
    # one content-aware re-ask (D1): quote the SPECIFIC failure — syntax
    # error and line for fragments, missing contract, or the format miss —
    # instead of the old generic format feedback. Loop semantics otherwise
    # unchanged: exactly one re-ask, then accept/reject.
    retry = router.route(
        "generate",
        f"Your previous reply was not usable: {problem}. "
        + _generation_prompt(parent_content[-2000:], asi_context, target_path),
        candidate_id=candidate_id,
        task_id=task_id,
        max_tokens=GENERATE_MAX_TOKENS,
    )
    retry_diff, retry_problem = _attempt(retry.get("response"))
    if retry_diff is not None:
        return retry_diff
    _log_proposer_failure(
        fail_log,
        task_id=task_id,
        candidate_id=candidate_id,
        attempts=[
            ("initial", problem, out.get("response")),
            ("re-ask", retry_problem, retry.get("response")),
        ],
    )
    return None


def efa_fix(
    router, failed_diff: str, stderr: str, *, task_id: str, candidate_id: str
) -> str | None:
    out = router.route(
        "repair",
        f"This diff failed to build/run:\n{failed_diff}\n\nstderr tail:\n"
        f"{stderr[-2000:]}\n\nReply with ONE corrected fenced ```diff block.",
        candidate_id=candidate_id,
        task_id=task_id,
    )
    if out.get("response") is None:
        return None
    return parse_llm_diff(out["response"])


def checkpoint(path: str | Path, state: dict) -> None:
    """OpenEvolve-compatible checkpoint dir: checkpoints/<task>/iter_<N>/."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(p)


def load_checkpoint(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError:
        return None  # corrupt checkpoint: caller restarts from previous
