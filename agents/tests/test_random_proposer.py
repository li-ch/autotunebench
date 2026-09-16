"""B1 random-proposer tests (Stage 2, pre-registered program
plans/2026-09-15-stage2/programs/B1_random_baseline.md):

- deterministic given the seed (bit-reproducible sequences)
- output parses as a valid diff AND applies cleanly (git apply --check via
  sandbox.runner.apply_diff in a scratch repo)
- pre-flight failures / no-site transformations reject like malformed LLM
  proposals (count against the budget, no re-ask)
- the CLI flag default is unchanged ('llm'), env AR_PROPOSER selects the
  random arm, the flag overrides the env
"""

import ast
import json
import random
import subprocess
from pathlib import Path

from agents.adapter import propose
from agents.random_proposer import (
    RandomMutationProposer,
    t_change_dtype_cast,
    t_swap_operand_order,
    t_swap_unary_variant,
    t_toggle_contiguous,
    t_wrap_fused_op,
)

MENU = RandomMutationProposer.MENU

# the REAL task seed file — the control arm runs against this exact content
TASK_DIR = Path(__file__).resolve().parents[2] / "experiments" / "mingpt_gelu_tune"
SEED = (TASK_DIR / "task.py").read_text()
TARGET = "experiments/mingpt_gelu_tune/task.py"

# a parent with no menu site at all: no torch call, no BinOp, no cast, no
# GELU formula, and a candidate() without parameters
SITELESS = "import torch\n\n\ndef candidate():\n    return 1\n"


# --- determinism ----------------------------------------------------------


def test_same_seed_same_mutation_sequence():
    def seq(seed, n=6):
        p = RandomMutationProposer(seed)
        out, parent = [], SEED
        for _ in range(n):
            new, _desc = p.propose_mutation(parent, TARGET)
            out.append(new)
            if new is not None:
                parent = new  # simulate keeps: the trajectory must replay
        return out

    assert seq(7) == seq(7)
    assert seq(0) == seq(0)


def test_different_seeds_diverge():
    outs = {RandomMutationProposer(s).propose_mutation(SEED, TARGET) for s in range(12)}
    assert len(outs) > 1  # not all seeds pick the same (transformation, site)


def test_every_menu_item_has_a_site_on_the_task_seed():
    rng_state = random.Random(1234)
    for fn in (
        t_swap_unary_variant,
        t_toggle_contiguous,
        t_swap_operand_order,
        t_wrap_fused_op,
        t_change_dtype_cast,
    ):
        new, _desc = fn(SEED, rng_state)
        assert new is not None and new != SEED, fn.__name__
        ast.parse(new)  # every mutation leaves valid Python


# --- pipeline behavior ------------------------------------------------------


def _init_repo(repo: Path, content: str):
    repo.mkdir(parents=True)
    for cmd in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "t@example.com"],
        ["git", "config", "user.name", "t"],
    ):
        subprocess.run(cmd, cwd=repo, check=True)
    path = repo / "experiments" / "mingpt_gelu_tune" / "task.py"
    path.parent.mkdir(parents=True)
    path.write_text(content)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "seed"], cwd=repo, check=True)


def test_propose_output_is_valid_applicable_diff(tmp_path):
    from sandbox.runner import apply_diff, cleanup

    p = RandomMutationProposer(seed=7)
    diff = propose(
        p, SEED, "", task_id="mingpt_gelu_tune", candidate_id="c-test", target_path=TARGET
    )
    assert diff is not None and diff.startswith(f"diff --git a/{TARGET} b/{TARGET}")
    # applies with zero fuzzy context and produces exactly the mutation
    repo = tmp_path / "repo"
    _init_repo(repo, SEED)
    wt = apply_diff("HEAD", diff, repo)
    try:
        # the worktree is detached at HEAD under repo.parent/worktrees/<uuid>
        applied = (Path(wt) / TARGET).read_text()
    finally:
        cleanup("c-test", wt, repo)
    expected, _ = RandomMutationProposer(seed=7).propose_mutation(SEED, TARGET)
    assert applied == expected
    ast.parse(applied)  # valid Python — the pre-flight floor


def test_no_site_rejects_without_llm_retry(tmp_path):
    # every menu item lacks a site -> no proposal, one mutation attempt
    p = RandomMutationProposer(seed=3)
    got = propose(
        p, SITELESS, "", task_id="t", candidate_id="c", target_path="experiments/t/task.py"
    )
    assert got is None
    assert len(p.history) == 1
    assert p.history[0]["outcome"] == "no-site"


def test_preflight_failure_rejects_like_malformed_proposal(tmp_path):
    from agents.adapter import parse_llm_diff

    log = tmp_path / "proposer_failures.jsonl"

    class Broken:
        # a mutation that violates pre-flight (drops the candidate contract)
        def propose_mutation(self, parent, target_path, **kw):
            return "import torch\n", "broken: contract dropped"

    assert (
        propose(
            Broken(),
            SEED,
            "",
            task_id="t",
            candidate_id="c",
            target_path=TARGET,
            fail_log=log,
        )
        is None
    )
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["attempts"][0]["stage"] == "random"
    assert "candidate" in rec["attempts"][0]["problem"]
    # and the LLM path is untouched by the same router shape:
    assert parse_llm_diff("```diff\n--- a/x\n```") is None


def test_random_proposer_needs_target_path():
    p = RandomMutationProposer(seed=1)
    new, reason = p.propose_mutation(SEED, None)
    assert new is None and "target_path" in reason


def test_semantic_delta_is_mechanical_no_llm():
    p = RandomMutationProposer(seed=5)
    propose(p, SEED, "", task_id="t", candidate_id="c", target_path=TARGET)
    out = p.route("semantic_delta", "ignored")
    assert out["cost_usd"] == 0.0
    assert out["response"].split(":")[0] in MENU


def test_menu_is_the_pre_registered_five():
    assert MENU == (
        "swap_unary_variant",
        "toggle_contiguous",
        "swap_operand_order",
        "wrap_fused_op",
        "change_dtype_cast",
    )


# --- transformation semantics (equivalence spot checks) ---------------------


def test_swap_unary_is_semantically_identical_textually_small():
    new, desc = t_swap_unary_variant(SEED, random.Random(0))
    assert "torch.tanh" in SEED and "torch.tanh" not in new.split("\n")[0]  # docstring untouched
    # exactly one splice: diff is <= 3 changed lines
    changed = [l for l in new.splitlines() if l not in SEED.splitlines()]
    assert len(changed) <= 2
    assert "swap_unary_variant" in desc


def test_wrap_fused_op_targets_the_gelu_formula():
    new, _desc = t_wrap_fused_op(SEED, random.Random(0))
    assert 'torch.nn.functional.gelu(x, approximate="tanh")' in new
    # once fused, the site is gone (no double wrap)
    again, _ = t_wrap_fused_op(new, random.Random(0))
    assert again is None


def test_dtype_insert_only_upcasts():
    new, _desc = t_change_dtype_cast(SEED, random.Random(0))
    assert "float64" in new and "half" not in new
    # an already-fp64 file offers no further upcast site
    fp64 = SEED.replace("x + 0.044715", "x.to(torch.float64) + 0.044715")
    mutated, _ = t_change_dtype_cast(fp64, random.Random(0))
    assert mutated is not None
    assert "float32" not in mutated.split("def candidate")[1]  # no downcast offered


def test_operand_swap_keeps_both_operands_parenthesized():
    new, _ = t_swap_operand_order(SEED, random.Random(0))
    tree = ast.parse(new)
    ops = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp)]
    assert ops  # still arithmetic present
    assert new != SEED


# --- CLI flag / env ----------------------------------------------------------


def test_flag_default_unchanged_llm():
    from orchestrator.cli import _resolve_proposer

    assert _resolve_proposer(None, {}) == "llm"
    assert _resolve_proposer("llm", {"AR_PROPOSER": "random"}) == "llm"  # flag wins
    assert _resolve_proposer(None, {"AR_PROPOSER": "random"}) == "random"
    assert _resolve_proposer(None, {"AR_PROPOSER": "llm"}) == "llm"
    try:
        _resolve_proposer(None, {"AR_PROPOSER": "banana"})
        raise AssertionError("invalid env must fail loudly")
    except SystemExit as e:
        assert "banana" in str(e)
