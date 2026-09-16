"""Task 4.2b token-budget tests: ``asi_to_prompt`` increment <=1500
tokens (design doc C4 acceptance). Tokens are counted with the
conservative word/punctuation estimator — rendered tokens, not schema
bytes (sub-plan 4.2b).
"""

from pathlib import Path

from asi.build_asi import build_asi
from asi.hints import PROMPT_TOKEN_BUDGET, asi_to_prompt, estimate_tokens

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text()


def test_estimator_is_conservative_upper_bound():
    # "57.5%" -> word/punct tokens ["57",".","5","%"] >= what a BPE
    # tokenizer would emit; empty text is zero
    assert estimate_tokens("57.5%") >= 3
    assert estimate_tokens("") == 0


def test_prompt_increment_within_budget():
    asi = build_asi(
        ncu_csv=load("gb10_p3_kernels.csv"),
        bench_result={"speedup_vs_baseline": 1.03, "p50_ms": 41.2},
    )
    prompt = asi_to_prompt(asi)
    assert estimate_tokens(prompt) <= PROMPT_TOKEN_BUDGET


def test_budget_enforced_under_hint_explosion():
    """More hints than fit: the tail is cut, the budget still holds, and
    the verdict + evidence lines survive."""
    base = build_asi(ncu_csv=load("gb10_p3_kernels.csv"))
    filler = {
        "mechanism": "mechanism-" + "x" * 60,
        "suggestion": "do " + "many things " * 80,
        "expected_effect": "effect " * 40,
        "confidence": "medium",
    }
    base["hints"] = [filler] * 40
    prompt = asi_to_prompt(base)
    assert estimate_tokens(prompt) <= PROMPT_TOKEN_BUDGET
    assert "further hints cut by token budget" in prompt
    assert "bottleneck=memory-bound" in prompt
    assert "evidence:" in prompt
    # at least the first hint survived
    assert "hint 1" in prompt


def test_prompt_carries_bottleneck_evidence_and_hints():
    asi = build_asi(ncu_csv=load("synthetic_memory_bound.csv"))
    prompt = asi_to_prompt(asi)
    assert "bottleneck=memory-bound" in prompt
    assert "dram=90" in prompt  # evidence numeric, compact
    assert "occupancy=20" in prompt
    assert "hint 1" in prompt
    assert "bench:" not in prompt  # no bench echo when bench_result absent
