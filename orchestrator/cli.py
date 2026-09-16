"""`ar` CLI (spec appendix C).

ar init     — deploy-check + config sanity, initialize program DB
ar propose  — one candidate generation (needs the C1 loop: Phase 3)
ar run      — start a tuning session (needs the C1 loop: Phase 3)
ar audit    — gate trigger rates, budget totals, missing semantic deltas
ar inspect  — trajectory mining via the pdb CLI
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # repo-root imports (pdb, router) for console use


def cmd_init(args) -> int:
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "deploy_check.py")], cwd=ROOT)
    if p.returncode != 0:
        return p.returncode
    from pdb import store

    conn = store.connect(args.db)
    conn.close()
    print(f"ar init: program DB ready at {args.db}")
    return 0


def _resolve_proposer(flag: str | None, env: dict) -> str:
    """--proposer flag > AR_PROPOSER env > default 'llm' (B1: 'random'
    selects the seeded random-mutation control arm — no LLM, no key)."""
    mode = flag or env.get("AR_PROPOSER") or "llm"
    if mode not in ("llm", "random"):
        raise SystemExit(
            f"ar run: unknown proposer {mode!r} (want 'llm' or 'random'; "
            f"check --proposer / AR_PROPOSER)"
        )
    return mode


def _resolve_engine_image(engine: str, root: Path) -> str:
    """task.yaml `engine:` -> the engines.yaml local_tag pin (B2).

    Default stays 'vllm' (ar-engine:vllm) so the spec_decode_pilot corpus
    keeps running byte-identically (regression-tested); `engine: sglang`
    resolves the digest-pinned ar-engine:sglang image. Only engine sections
    carrying a local_tag are selectable."""
    import yaml

    engines = yaml.safe_load((root / "config" / "engines.yaml").read_text())
    pin = engines.get(engine)
    if not isinstance(pin, dict) or "local_tag" not in pin:
        known = sorted(k for k, v in engines.items() if isinstance(v, dict) and "local_tag" in v)
        raise SystemExit(
            f"ar run: unknown engine {engine!r} in task.yaml "
            f"(engines.yaml pins with local_tag: {known})"
        )
    return pin["local_tag"]


def cmd_run(args) -> int:
    import os

    import yaml

    from agents.loop import SearchLoop
    from agents.proposer import FlagSpaceProposer
    from orchestrator.executor import SSHExecutor

    proposer_mode = _resolve_proposer(args.proposer, dict(os.environ))
    tdir = ROOT / "experiments" / args.task
    spec = yaml.safe_load((tdir / "task.yaml").read_text())
    kind = spec.get("kind", "engine")
    surface = {
        f"{kind}_tasks": {  # G1 reads the section matching SearchLoop.kind
            "whitelist_globs": spec.get("modification_surface", {}).get(
                "whitelist_globs", ["experiments/**"]
            )
        },
        "forbidden_patterns": spec.get("modification_surface", {}).get("forbidden_patterns", []),
    }
    devices = yaml.safe_load((ROOT / "config" / "autoresearch.yaml").read_text())["devices"]
    box = args.box or next(d for d, s in devices.items() if s["role"] == "primary_exec")
    asi_cfg = yaml.safe_load((ROOT / "config" / "autoresearch.yaml").read_text()).get("asi", {})

    if proposer_mode == "random" and kind != "kernel":
        # the mutation menu operates on full candidate files (target_path
        # mode); the engine arm's config-diff surface has no equivalent
        print("ar run: --proposer random supports kernel tasks only (full-file mutation surface)")
        return 2

    if kind == "kernel":
        executor = SSHExecutor(box, args.task, kind="kernel", timebox_s=spec.get("timebox_s", 300))
        if proposer_mode == "random":
            if args.dry_run:
                print("ar run: --dry-run is the engine/flag-space path only")
                return 2
            from agents.random_proposer import RandomMutationProposer

            proposer = RandomMutationProposer(
                seed=args.seed, trace=ROOT / "observability" / "random_proposer_trace.jsonl"
            )
            print(
                f"ar run: proposer=random seed={args.seed} (B1 control arm; no LLM calls)",
                flush=True,
            )
        else:
            from router.ledger import Ledger
            from router.route import Router, load_l4_key

            rcfg = yaml.safe_load((ROOT / "config" / "router.yaml").read_text())
            provider = rcfg["routing"]["l4_model"].get("provider", "anthropic")
            if not load_l4_key(provider, ROOT):
                print(
                    f"ar run: kernel tasks drive the paid L4 proposer but no "
                    f"{provider} key is available. Provide it via the provider "
                    f"env var or a gitignored {provider}_key file at the repo "
                    f"root (router.route.load_l4_key); keys never live in config."
                )
                return 2
            if args.dry_run:
                print("ar run: --dry-run is the engine/flag-space path only")
                return 2
            proposer = Router(
                rcfg, Ledger(ROOT / "router" / "ledger" / "ledger.jsonl"), key_root=ROOT
            )
    else:
        proposer = FlagSpaceProposer(
            spec,
            tdir / "launch_config.yaml",
            seed=args.seed,
            config_relpath=f"experiments/{args.task}/launch_config.yaml",
        )
        # B2: task.yaml `engine:` selects the pinned engine image (default
        # vllm — the spec_decode_pilot corpus must keep running unchanged)
        executor = (
            None
            if args.dry_run
            else SSHExecutor(
                box,
                args.task,
                engine_image=_resolve_engine_image(spec.get("engine", "vllm"), ROOT),
            )
        )

    if args.dry_run:
        from gates.g1_static import check_g1_static
        from sandbox.runner import CandidateRejected, apply_diff, cleanup

        for i in range(args.budget):
            out = proposer.route("generate", "")
            diff = out["response"].split("```diff\n", 1)[1].rsplit("```", 1)[0]
            v = check_g1_static(diff, "engine", surface)
            wt = None
            try:
                wt = apply_diff("HEAD", diff, ROOT)
                print(f"[{i + 1}] {out['sampled_config']} -> {v.status}", flush=True)
            except CandidateRejected as e:
                print(f"[{i + 1}] APPLY-REJECT: {e}", flush=True)
            finally:
                if wt:
                    cleanup(f"dry{i}", wt, ROOT)
        return 0

    from pdb import store

    conn = store.connect(args.db)
    if not args.force:
        done = conn.execute(
            "SELECT COUNT(*) FROM variants WHERE task_id = ? "
            "AND status IN ('committed','rejected')",
            (args.task,),
        ).fetchone()[0]
        if done >= 100:
            print(
                f"ar run: task {args.task!r} already has {done} recorded "
                f"iterations (>=100); refusing to burn GPU on a saturated "
                f"search. Pass --force to run anyway."
            )
            return 0
    loop = SearchLoop(
        repo=ROOT,
        executor=executor,
        router=proposer,
        conn=conn,
        surface=surface,
        task_id=args.task,
        kind=kind,
        root=ROOT,
        parent_content=(
            ""
            if kind == "engine"
            # read from the HEAD blob: candidates apply at HEAD, so the
            # parent must match it exactly (working-tree drift = unappliable
            # synthesized diffs, 2026-09-14 gelu_tune)
            else subprocess.run(
                ["git", "show", f"HEAD:experiments/{args.task}/{spec['entry']}"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        ),
        asi_enabled=(not args.no_asi) and bool(asi_cfg.get("enabled", True)),
        target_path=None if kind == "engine" else f"experiments/{args.task}/{spec['entry']}",
    )
    if proposer_mode == "random":
        # seed goes into the run record (B1 pre-registration: reproducible
        # given seed + trajectory); run_scope joins the trace/DB rows
        from orchestrator.audit import append_audit

        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        append_audit(
            ROOT / "observability/audit.log",
            "run_start",
            {
                "task": args.task,
                "proposer": "random",
                "seed": args.seed,
                "budget": args.budget,
                "asi_enabled": loop.asi_enabled,
                "run_scope": loop.run_scope,
                "head": head,
            },
        )
    result = loop.run(args.budget)
    print(f"ar run: {json.dumps(result)}", flush=True)
    return 0


def _since_cutoff(raw: str):
    """Parse --since (date or ISO datetime; naive input assumed UTC)."""
    from datetime import UTC, datetime

    d = datetime.fromisoformat(raw)
    return d.replace(tzinfo=UTC) if d.tzinfo is None else d


def _protocol_sweep(conn, task_id: str) -> dict:
    """READ-ONLY out-of-protocol data sweep (Task 5.3a continuation):
    list pre-freeze variants whose STORED projection would fail the frozen
    protocol's testable rules. No DB mutations, no deletions — a report.

    Coverage honesty: pre-freeze rows store only the metrics projection of
    the harness result (p50_ms / speedup_vs_baseline [+ cross_seed_std]);
    result["seeds"] and the engine per-config percentile blocks were never
    persisted, so MUST-reject (a) cannot be re-adjudicated from the DB —
    those rows are reported as unverifiable, not as violations."""
    from pdb.ingest_validate import load_protocol

    frozen_at = load_protocol()["frozen"]["date"]
    would_reject = []
    measured = unverifiable_seeds = 0
    for r in conn.execute(
        "SELECT id, created_at, metrics FROM variants WHERE task_id = ? "
        "AND created_at < ? ORDER BY created_at",
        (task_id, frozen_at),
    ):
        metrics = json.loads(r["metrics"])
        p50 = metrics.get("p50_ms")
        speedup = metrics.get("speedup_vs_baseline")
        if p50 is None and speedup is None:
            continue  # measurement-less record (exec/gate failure) — admissible
        measured += 1
        unverifiable_seeds += 1  # seeds were not persisted pre-freeze
        if p50 is None or speedup is None:
            would_reject.append({"id": r["id"], "why": "timing lacks p50_ms"})
    return {
        "scope": f"pre-freeze variants (created_at < {frozen_at})",
        "checked_rows": measured,
        "would_reject": would_reject,
        "unverifiable": {
            "seeds_not_stored": unverifiable_seeds,
            "reason": "pre-freeze rows keep only the metrics projection; "
            "result['seeds'] cannot be re-adjudicated from the DB",
        },
    }


def cmd_audit(args) -> int:
    from datetime import UTC, datetime
    from pdb import store

    conn = store.connect(args.db)
    rows = [
        dict(r)
        for r in conn.execute(
            "SELECT status, gate_results, semantic_delta, cost_usd, gpu_seconds, "
            "llm_queries, created_at FROM variants WHERE task_id = ?",
            (args.task,),
        )
    ]
    if args.since is not None:
        cutoff = _since_cutoff(args.since)
        kept = []
        for r in rows:  # created_at is store-written ISO-8601 UTC
            try:
                ts = datetime.fromisoformat(r["created_at"])
            except ValueError:  # unparseable: cannot prove in-window -> filtered
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            if ts >= cutoff:
                kept.append(r)
        rows = kept
    gate_fail: dict[str, int] = {}
    delta_missing = 0
    for r in rows:
        if r["semantic_delta"] in ("", "TODO"):
            delta_missing += 1
        for g, v in json.loads(r["gate_results"]).items():
            if v.get("status") == "fail":
                gate_fail[g] = gate_fail.get(g, 0) + 1
    out = {
        "task": args.task,
        "since": args.since,  # null = full history (Task 5.3a, additive)
        "variants": len(rows),
        "by_status": {
            s: sum(1 for r in rows if r["status"] == s)
            for s in ("proposed", "committed", "rejected", "quarantined")
        },
        "gate_failures": gate_fail,
        "semantic_delta_missing": delta_missing,
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "total_gpu_seconds": sum(r["gpu_seconds"] for r in rows),
        "gpu_seconds_total": sum(r["gpu_seconds"] for r in rows),
        "llm_queries_total": sum(r["llm_queries"] for r in rows),
    }
    if args.sweep:
        out["protocol_sweep"] = _protocol_sweep(conn, args.task)
    print(json.dumps(out, indent=1))
    return 0


def cmd_inspect(args) -> int:
    from pdb.cli import main as pdb_main

    return pdb_main(["--db", args.db] + args.pdb_args)


def cmd_not_yet(name: str):
    def _cmd(_args) -> int:
        print(
            f"ar {name}: requires the C1 agent loop (Phase 3, spec T6/T13). "
            f"Not available yet — see plans/ for the current phase."
        )
        return 2

    return _cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ar")
    ap.add_argument("--db", default=str(ROOT / "pdb" / "variants.db"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init").set_defaults(fn=cmd_init)
    sub.add_parser("propose").set_defaults(fn=cmd_not_yet("propose"))
    a = sub.add_parser("run")
    a.add_argument("--task", required=True)
    a.add_argument("--budget", type=int, default=10)
    a.add_argument("--strategy", default="greedy", choices=["greedy"])
    a.add_argument("--box")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument(
        "--proposer",
        choices=["llm", "random"],
        default=None,
        help="proposer arm: 'llm' (default, paid L4 generate) or 'random' "
        "(B1 seeded random-mutation control, kernel tasks only, $0 API; "
        "env AR_PROPOSER is the fallback default)",
    )
    a.add_argument("--dry-run", action="store_true")
    a.add_argument(
        "--force",
        action="store_true",
        help="run even if the task already has >=100 recorded iterations",
    )
    a.add_argument(
        "--no-asi",
        action="store_true",
        help="disable ASI for this cohort (the M11 A/B off-arm; overrides config asi.enabled)",
    )
    a.set_defaults(fn=cmd_run)
    a = sub.add_parser("audit")
    a.add_argument("--task", required=True)
    a.add_argument(
        "--since",
        default=None,
        help="only variants with created_at >= this date/datetime (ISO; e.g. 2026-09-14)",
    )
    a.add_argument(
        "--sweep",
        action="store_true",
        help="add the read-only out-of-protocol data sweep for pre-freeze variants",
    )
    a.set_defaults(fn=cmd_audit)
    a = sub.add_parser("inspect")
    a.add_argument("pdb_args", nargs=argparse.REMAINDER)
    a.set_defaults(fn=cmd_inspect)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
