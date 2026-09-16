"""D1 (owner decision 2026-09-15, Option 1 + owner note): controlled
deepseek-flash vs deepseek-v4-pro comparison on the codegen path.

Fixed task mingpt_gelu_tune, the FIXED prompt/format pipeline
(agents.adapter.propose with the D1 pre-flight + content-aware re-ask +
16K token budget), N proposals per model selected via the AR_L4_MODEL
knob. Isolated ledger file (router/ledger is gitignored) so the
comparison's rows never count against any task's budget; totals are
reported. Hard guard: stop when cumulative cost exceeds --max-usd.

Usage: python scripts/d1_proposer_compare.py [--n 20] [--max-usd 5.0]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.adapter import _fence_content, parse_full_file, preflight_check, propose
from router.ledger import Ledger
from router.route import Router

TASK = "mingpt_gelu_tune"
ENTRY = "task.py"
TARGET = f"experiments/{TASK}/{ENTRY}"
LEDGER_PATH = ROOT / "router/ledger/ledger-d1-comparison.jsonl"


def head_parent() -> str:
    """Same parent the loop sees: the HEAD blob (cli.py parity)."""
    return subprocess.run(
        ["git", "show", f"HEAD:{TARGET}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


class RecordingRouter:
    """Delegate to the real Router; record every reply per candidate."""

    def __init__(self, inner: Router):
        self.inner = inner
        self.replies: dict[str, list[str | None]] = {}

    def route(self, task_type, payload, *a, **kw):
        out = self.inner.route(task_type, payload, *a, **kw)
        if task_type == "generate":
            cid = kw.get("candidate_id", "?")
            self.replies.setdefault(cid, []).append(out.get("response"))
        return out

    @property
    def ledger(self):
        return self.inner.ledger


def classify_initial(reply: str | None, parent: str) -> dict:
    """Parse-level / preflight-level verdicts on the FIRST reply (before
    any re-ask) — the model-quality signal, independent of the repair
    machinery."""
    if reply is None:
        return {"parse_valid": False, "ast_valid": False, "reason": "no response"}
    diff = parse_full_file(reply, parent, TARGET)
    if diff is None:
        return {"parse_valid": False, "ast_valid": False, "reason": "no parseable full file"}
    fenced = _fence_content(reply, "python") or _fence_content(reply, "") or ""
    problem = preflight_check(fenced, parent)
    return {
        "parse_valid": True,
        "ast_valid": problem is None,
        "reason": problem or "ok",
    }


def run_arm(model: str, parent: str, n: int, max_usd: float, spent_before: float) -> dict:
    import os

    os.environ["AR_L4_MODEL"] = model
    import yaml

    rcfg = yaml.safe_load((ROOT / "config/router.yaml").read_text())
    ledger = Ledger(LEDGER_PATH)
    router = RecordingRouter(Router(rcfg, ledger, key_root=ROOT))
    rows = []
    for i in range(1, n + 1):
        cid = f"d1cmp-{model}-it{i}"
        diff = propose(
            router,
            parent,
            "",
            task_id="d1_compare",
            candidate_id=cid,
            target_path=TARGET,
        )
        calls = [r for r in ledger.records() if r["candidate_id"] == cid]
        first = router.replies.get(cid, [None])[0]
        verdict = classify_initial(first, parent)
        rows.append(
            {
                "it": i,
                "candidate_id": cid,
                "accepted": diff is not None,
                "calls": len(calls),
                "tokens_out": [c["tokens_out"] for c in calls],
                "tokens_in": [c["tokens_in"] for c in calls],
                "cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
                **verdict,
            }
        )
        spent = spent_before + sum(r["cost_usd"] for r in ledger.records())
        print(
            f"[{model}] it{i}: accepted={diff is not None} "
            f"parse={verdict['parse_valid']} ast={verdict['ast_valid']} "
            f"calls={len(calls)} cost=${rows[-1]['cost_usd']:.6f} "
            f"({verdict['reason'][:60]}) — cumulative ${spent:.4f}",
            flush=True,
        )
        if spent >= max_usd:
            print(f"[{model}] BUDGET CAP ${max_usd:.2f} hit after it{i} — stopping", flush=True)
            rows[-1]["stopped_at_cap"] = True
            break
    return {"model": model, "rows": rows}


def summarize(arm: dict) -> dict:
    rows = arm["rows"]
    n = len(rows)
    toks = [t for r in rows for t in r["tokens_out"]]
    acc = [r for r in rows if r["accepted"]]
    parse_ok = sum(1 for r in rows if r["parse_valid"])
    ast_ok = sum(1 for r in rows if r["ast_valid"])
    cost = sum(r["cost_usd"] for r in rows)
    return {
        "model": arm["model"],
        "n": n,
        "valid_diff_rate": round(parse_ok / n, 3),
        "ast_valid_rate": round(ast_ok / n, 3),
        "accepted_rate": round(len(acc) / n, 3),
        "llm_calls": sum(r["calls"] for r in rows),
        "tokens_out_mean": round(statistics.mean(toks), 1) if toks else 0,
        "tokens_out_median": round(statistics.median(toks), 1) if toks else 0,
        "cost_total_usd": round(cost, 4),
        "cost_per_proposal_usd": round(cost / n, 6) if n else 0,
        "cost_per_valid_usd": round(cost / len(acc), 6) if acc else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-usd", type=float, default=5.00)
    args = ap.parse_args()
    parent = head_parent()
    print(f"parent: HEAD:{TARGET} ({len(parent.splitlines())} lines)", flush=True)
    arms = []
    spent = 0.0
    for model in ("deepseek-flash", "deepseek-v4-pro"):
        arm = run_arm(model, parent, args.n, args.max_usd, spent)
        spent += sum(r["cost_usd"] for r in arm["rows"])
        arms.append(arm)
        if spent >= args.max_usd:
            print(f"TOTAL BUDGET CAP ${args.max_usd:.2f} hit — skipping remaining arms", flush=True)
            break
    out = {
        "task": TASK,
        "n_per_model": args.n,
        "budget_cap_usd": args.max_usd,
        "spent_total_usd": round(spent, 4),
        "summaries": [summarize(a) for a in arms],
        "detail": arms,
    }
    dst = ROOT / "out/d1-comparison.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summaries"], indent=1), flush=True)
    print(f"detail -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
