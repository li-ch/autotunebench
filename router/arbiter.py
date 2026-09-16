"""L5 Performance Arbiter (spec C5 interface; Task 4.3b, session 6).

``arbiter_verdict(history, score_bin, asi) -> {verdict, rationale, source}``

Verdicts are RULES, always: ``accept`` (the search's best reached the
task's accept bar), ``stop`` (budget exhausted or plateau), ``continue``
otherwise. When a router is supplied, the L5 tier (same strong API model
as L4, ledger tier 5, query-cap counted) composes the RATIONALE only —
a model can never talk the system into ``accept`` (anti-reward-hacking:
verdict surfaces are architectural, not LLM judgment). The rationale
travels with the trajectory per spec.

``history`` is the per-iteration score_bin sequence (strings, or dicts
carrying ``score_bin``); bins order derives from gates.yaml
``milestone_bins`` via asi.score — the single source.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from asi.score import load_milestone_bins

VERDICTS = frozenset({"accept", "continue", "stop"})


def _bin_ranks(bins: Sequence[float] | None) -> dict[str, int]:
    labels = ["<1.0"] + [f">={b}" for b in (bins or load_milestone_bins())]
    return {label: rank for rank, label in enumerate(labels)}


def _hist_bins(history: Sequence) -> list[str]:
    out = []
    for item in history:
        out.append(item["score_bin"] if isinstance(item, Mapping) else item)
    return out


def arbiter_verdict(
    history: Sequence,
    score_bin: str,
    asi: Mapping | None = None,
    *,
    accept_bin: str = ">=1.05",
    plateau_iters: int = 10,
    budget_exhausted: bool = False,
    router=None,
    candidate_id: str = "adhoc",
    task_id: str = "adhoc",
    bins: Sequence[float] | None = None,
) -> dict:
    ranks = _bin_ranks(bins)
    hist = _hist_bins(history)
    best = max((ranks.get(h, 0) for h in hist), default=0)
    best_bin = next(lb for lb, r in ranks.items() if r == best) if hist else "<1.0"

    last_improve = -1
    walk = -1
    for i, h in enumerate(hist):
        r = ranks.get(h, 0)
        if r > walk:
            walk, last_improve = r, i
    since_improvement = (len(hist) - 1 - last_improve) if hist else 0

    if best >= ranks[accept_bin]:
        verdict, core = (
            "accept",
            f"best bin {best_bin} reached the accept bar {accept_bin} after {len(hist)} iterations",
        )
    elif budget_exhausted:
        verdict, core = (
            "stop",
            f"budget exhausted with best bin {best_bin} after {len(hist)} iterations",
        )
    elif len(hist) >= plateau_iters and since_improvement >= plateau_iters:
        verdict, core = (
            "stop",
            f"plateau: no bin improvement for {since_improvement} iterations (best {best_bin})",
        )
    else:
        asi_note = ""
        if asi and asi.get("bottleneck_class"):
            asi_note = f"; current ASI bottleneck: {asi['bottleneck_class']}"
        verdict, core = (
            "continue",
            (
                f"best {best_bin} after {len(hist)} iterations, "
                f"{since_improvement} since last improvement{asi_note}"
            ),
        )

    rationale, source = core, "rules"
    if router is not None:
        llm = _llm_rationale(
            router,
            verdict,
            core,
            history_length=len(hist),
            candidate_id=candidate_id,
            task_id=task_id,
        )
        if llm:
            rationale, source = f"{core}. Arbiter: {llm}", "rules+llm"
    return {"verdict": verdict, "rationale": rationale, "source": source}


def _llm_rationale(
    router, verdict: str, facts: str, *, history_length: int, candidate_id: str, task_id: str
) -> str | None:
    prompt = (
        f"Search status: {facts}. Deterministic verdict: {verdict}. "
        "Write 1-3 sentences of rationale for the trajectory log. "
        'Reply as JSON {"rationale": "..."}.'
    )
    out = router.route("arbiter", prompt, max_tier=5, candidate_id=candidate_id, task_id=task_id)
    if out.get("response") is None:
        return None  # L5 unavailable: rules verdict stands, rationale stays local
    import json

    try:
        obj = json.loads(out["response"])
        text = obj.get("rationale") if isinstance(obj, dict) else None
    except (ValueError, TypeError):
        text = None
    return text or None
