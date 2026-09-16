"""Greedy search loop (spec C1 greedy tier): propose -> G1 -> sandbox ->
harness -> G2/G3 -> score -> ratchet -> DB. EFA repairs failures <=3 times.

Strategy=greedy means single-island: no island migration, no MAP-Elites
logging (those belong to the evolution tier; asserting their absence is a
spec acceptance test).
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.adapter import checkpoint, propose, ratchet_compare
from asi.score import load_milestone_bins
from gates.g1_static import check_g1_static
from gates.g2_runtime import check_g2_runtime
from gates.g3_correctness import check_g3_correctness
from gates.schema import gate_results
from harness.kernel_bench import fair_score_bins
from orchestrator import iteration_log
from orchestrator.audit import append_audit
from sandbox.runner import CandidateRejected, apply_diff, cleanup

CHECKPOINT_EVERY = 10
EFA_MAX_RETRIES = 3


class SearchLoop:
    def __init__(
        self,
        *,
        repo,
        executor,
        router,
        conn,
        surface,
        task_id: str,
        kind: str = "kernel",
        bins: list[float] | None = None,
        root: Path | None = None,
        parent_content: str = "",
        asi_enabled: bool = True,
        target_path: str | None = None,
    ):
        self.repo = Path(repo)
        self.executor = executor  # .run(candidate_id, worktree, task) -> measurement
        self.router = router
        self.conn = conn
        self.surface = surface
        self.task_id = task_id
        self.kind = kind
        self.bins = bins or load_milestone_bins()  # gates.yaml single source (spec C4)
        self.root = root or Path.cwd()
        self.parent_content = parent_content
        # config/autoresearch.yaml asi.enabled — the M11 ablation switch.
        # False = the pilot's AD5 scalar mode (asi=None everywhere), which is
        # the off-arm of the Phase-4 A/B.
        self.asi_enabled = asi_enabled
        # modifiable file the LLM diffs against (kernel tasks; keeps the
        # proposal path-exact instead of letting the model guess)
        self.target_path = target_path
        # chained apply base: starts at HEAD, then each kept candidate's
        # worktree commit (lineage semantics — child proposals build on the
        # kept parent, never on a HEAD that does not contain it). B4: the
        # advance is KERNEL-TASK ONLY — see the keep block in step().
        self.base_commit = "HEAD"
        # D10 (owner decision 2026-09-15): run-unique scope so candidate
        # ids — and everything keyed by them (out/<cid> result dirs,
        # ledger rows, iterations.jsonl ids) — never collide across runs
        # of the same task (2026-09-14 P6: R2's out/ overwrote R1's
        # it1–it7; some ledger candidate_ids appeared 11x). task_id stays
        # the leading component, so DB-side grouping by variants.task_id
        # (ar audit, saturation checks) is unaffected. Historical data is
        # not migrated.
        self.run_scope = uuid.uuid4().hex[:8]
        # C4 -> C1 feedback: the prompt projection of the last kept
        # candidate's ASI (the "text gradient"); "" until a keep produces one
        self.last_asi_prompt = ""
        self.best_bin = "<1.0"
        self.best_id = None
        self.iteration = 0

    # -- one full iteration; returns the new variant id or None ----------
    def _build_asi(self, measurement: dict) -> dict | None:
        """C4 ASI hook: returns None unless asi is enabled AND the executor
        carried a profiling source — `ncu_csv` (D3c: ratchet-keeps only) or
        `engine_log`. Sources are attached by the integration session; until
        then (and whenever asi.enabled=false) the loop runs scalar-score-only,
        which is the pilot's AD5 mode and the off-arm of the M11 A/B."""
        if not self.asi_enabled:
            return None
        ncu_csv = (measurement or {}).get("ncu_csv")
        engine_log = (measurement or {}).get("engine_log")
        if ncu_csv is None and engine_log is None:
            return None
        from asi.build_asi import build_asi

        bench = (measurement.get("harness_result") or {}).get("timing") or {}
        return build_asi(ncu_csv=ncu_csv, engine_log=engine_log, bench_result=bench)

    def _commit_kept(self, wt: str, cid: str) -> str | None:
        """Commit the kept candidate in its worktree; return the sha (or
        None — on failure the chain stays at the previous base and the
        iteration is still kept). The commit survives worktree cleanup via
        the shared object store."""
        import subprocess

        try:
            for args in (
                ["git", "-C", wt, "add", "-A"],
                ["git", "-C", wt, "commit", "-qm", f"kept candidate {cid}"],
            ):
                if subprocess.run(args, capture_output=True, text=True).returncode != 0:
                    return None
            p = subprocess.run(
                ["git", "-C", wt, "rev-parse", "HEAD"], capture_output=True, text=True
            )
            return p.stdout.strip() if p.returncode == 0 else None
        except OSError:
            return None

    def _kept_file_content(self, wt: str, diff: str) -> str | None:
        """Read the diffed file from the worktree so the next proposal
        diffs against the kept version (LLM-proposer hill climbing)."""
        try:
            path = next(l[6:] for l in diff.splitlines() if l.startswith("+++ b/"))
            return (Path(wt) / path).read_text()
        except (StopIteration, OSError, ValueError):
            return None

    def _profile_kept(self, cid: str, wt: str) -> str | None:
        """NCU the kept candidate via the executor (D3c). The executor
        re-stages the remote worktree from the Mac-side wt itself (P5 fix
        (b) — run()'s H2 tail already deleted it); a None return just
        records without ASI (spec degraded mode)."""
        profile = getattr(self.executor, "profile", None)
        if profile is None:
            return None
        try:
            return profile(cid, wt)
        except Exception as exc:  # noqa: BLE001 - profiling must never fail a keep
            print(f"[{cid}] profile failed (degrading to no-ASI): {exc!r}", flush=True)
            return None

    def _semantic_delta(self, diff: str, cid: str) -> str | None:
        """L4 one-line semantic description of a kept diff (spec §6: ASI and
        semantic delta pair into the DB). Falls back to the score bin when
        the router has no L4 or the call fails."""
        try:
            out = self.router.route(
                "semantic_delta",
                f"Describe this performance diff in one short sentence:\n{diff[:3000]}",
                candidate_id=cid,
                task_id=self.task_id,
            )
        except Exception:  # noqa: BLE001 - description is best-effort
            return None
        text = out.get("response")
        return text.strip().strip('"')[:200] if text else None

    def _iteration_cost(self, cid: str, measurement: dict) -> float:
        """Sum this candidate's ledger charges (API) + measured GPU cost is
        tracked separately as gpu_seconds; executor-reported cost (engine
        path) is the fallback when no ledger rows exist."""
        ledger = getattr(self.router, "ledger", None)
        if ledger is None:
            return measurement.get("cost_usd", 0.0)
        charged = sum(r["cost_usd"] for r in ledger.records() if r.get("candidate_id") == cid)
        return charged or measurement.get("cost_usd", 0.0)

    def _llm_queries(self, cid: str) -> int:
        """Real per-candidate LLM call count from the ledger; the constant 1
        stays for ledger-less proposers (the pilot's flag-space mode)."""
        ledger = getattr(self.router, "ledger", None)
        if ledger is None:
            return 1
        return sum(1 for r in ledger.records() if r.get("candidate_id") == cid) or 1

    def step(self) -> str | None:
        self.iteration += 1
        # D10: run-scoped id — see self.run_scope. Format:
        # {task_id}-{run_scope}-it{N} (globally unique across runs).
        cid = f"{self.task_id}-{self.run_scope}-it{self.iteration}"
        wt = None
        try:
            diff = propose(
                self.router,
                self.parent_content,
                self.last_asi_prompt,  # C4 -> C1: the text gradient
                task_id=self.task_id,
                candidate_id=cid,
                target_path=self.target_path,
                # D1: bounded raw-reply capture on failed proposals
                fail_log=self.root / "observability/proposer_failures.jsonl",
            )
            if diff is None:
                # "proposer", not "LLM": the B1 random arm rejects here too
                # (no-site transformation / pre-flight failure)
                return self._record(
                    None, cid, None, "rejected", detail="no valid diff from proposer", cost=0.0
                )
            g1 = check_g1_static(diff, self.kind, self.surface)
            if g1.status == "fail":
                append_audit(
                    self.root / "observability/audit.log",
                    "gate_reject",
                    {"gate": "G1", "candidate": cid, "why": g1.detail},
                )
                return self._record(diff, cid, None, "rejected", detail=g1.detail, cost=0.0)

            wt = apply_diff(self.base_commit, diff, self.repo)
            measurement = self.executor.run(cid, wt, self.task_id)
            if measurement.get("skipped"):
                # box busy: not a candidate fault — no variant recorded, and
                # the iteration is refunded (spec C2 scheduling hygiene)
                self.iteration -= 1
                print(f"[{cid}] SKIPPED: {measurement['skipped']}", flush=True)
                return None
            if not measurement.get("harness_result"):
                # execution failure (boot/timeout/OOM) — EFA territory, never
                # a gate verdict: gates must not judge empty measurements
                detail = (
                    f"execution failed (exit={measurement.get('exit_code')}): "
                    f"{(measurement.get('stderr') or '')[-300:]}"
                )
                append_audit(
                    self.root / "observability/audit.log",
                    "exec_failure",
                    {"candidate": cid, "exit": measurement.get("exit_code")},
                )
                return self._record(diff, cid, None, "rejected", detail=detail, cost=0.0)
            for gate_fn in (check_g2_runtime, check_g3_correctness):
                verdict = gate_fn(measurement.get("harness_result", measurement))
                if verdict.status == "fail":
                    append_audit(
                        self.root / "observability/audit.log",
                        "gate_reject",
                        {"gate": gate_fn.__name__, "candidate": cid},
                    )
                    return self._record(
                        diff, cid, measurement, "rejected", detail=verdict.detail, cost=0.0
                    )

            timing = (measurement.get("harness_result", {}) or {}).get("timing") or {}
            speedup = timing.get("speedup_vs_baseline") or 0.0
            new_bin = fair_score_bins(speedup, self.bins)
            keep = ratchet_compare(new_bin, self.best_bin)
            status = "committed" if keep else "rejected"
            semantic_delta = new_bin
            if keep:
                self.best_bin, self.best_id = new_bin, cid
                # chain the base: commit the kept candidate so the next
                # proposal applies on top of it, and hill-climb the prompt
                # context to the kept file — for the LLM/mutation proposers
                # (kernel tasks) whose diffs are increments against
                # parent_content. B4: flag-space (engine-kind) proposals are
                # complete config states anchored at the task's initial
                # launch_config, not increments — chaining the apply base
                # makes every later base-anchored hunk conflict (B3:
                # 11/11 apply-rejects after the first keep) and would
                # measure chain-head+delta instead of the sampled config.
                # Engine tasks keep applying at HEAD — the M1 corpus
                # semantics (the 181-iteration corpus predates b219e3e).
                if self.kind == "kernel":
                    chained = self._commit_kept(wt, cid)
                    if chained:
                        self.base_commit = chained
                    self.parent_content = self._kept_file_content(wt, diff) or self.parent_content
                # D3c: NCU only on ratchet-keeps (rejected candidates are
                # never profiled); profiling faults degrade to no-ASI, they
                # never fail the candidate
                if self.asi_enabled:
                    profiled = self._profile_kept(cid, wt)
                    if profiled:
                        measurement["ncu_csv"] = profiled
                semantic_delta = self._semantic_delta(diff, cid) or new_bin
            asi = self._build_asi(measurement)
            if keep and asi:
                from asi.hints import asi_to_prompt

                self.last_asi_prompt = asi_to_prompt(asi)  # feed iteration N+1
            return self._record(
                diff,
                cid,
                measurement,
                status,
                detail=semantic_delta,
                cost=self._iteration_cost(cid, measurement),
                bin_=new_bin,
                asi=asi,
            )
        except CandidateRejected as e:
            # EFA: repair loops live in Phase 3 wiring; a rejected apply is final here.
            # Keep the diff in the record — apply-reject postmortems need it
            # (the 2026-09-14 gelu_tune runs were undebuggable with +none).
            return self._record(diff, cid, None, "rejected", detail=str(e), cost=0.0)
        finally:
            if wt:
                cleanup(cid, wt, self.repo)

    def run(self, n: int) -> dict:
        for _ in range(n):
            self.step()
            if self.iteration % CHECKPOINT_EVERY == 0:
                checkpoint(
                    self.root / f"checkpoints/{self.task_id}/iter_{self.iteration}",
                    {
                        "best_bin": self.best_bin,
                        "best_id": self.best_id,
                        "iteration": self.iteration,
                    },
                )
        return {"best_bin": self.best_bin, "best_id": self.best_id, "iterations": self.iteration}

    def _record(self, diff, cid, measurement, status, *, detail, cost, bin_=None, asi=None):
        from pdb import store

        harness = (measurement or {}).get("harness_result", {}) or {}
        timing = harness.get("timing") or {}
        engine_cfg0 = ((harness.get("engine") or {}).get("configs") or [{}])[0]
        metrics = {"p50_ms": None, "speedup_vs_baseline": None, "cross_seed_std": None, **timing}
        metrics["cross_seed_std"] = timing.get("cross_seed_std", engine_cfg0.get("cross_seed_std"))
        gpu_seconds = (measurement or {}).get("wall_s", 0.0)
        vid = store.new_variant(
            self.conn,
            task_id=self.task_id,
            diff=diff or "+none",
            semantic_delta=detail[:200],
            metrics=metrics,
            hw_fingerprint=harness.get("hw_fingerprint", {}),
            gate_results=gate_results({}),  # detailed verdicts land with C6 wiring
            cost_usd=cost,
            gpu_seconds=gpu_seconds,
            llm_queries=self._llm_queries(cid),
            asi=asi,
            score_bin=bin_,
            result=harness or None,  # frozen-protocol ingest check (Task 5.3a)
            kind=self.kind,
        )
        store.transition(self.conn, vid, status)
        iteration_log.append(
            self.root / "observability/iterations.jsonl",
            iteration_log.build_record(
                iteration_id=cid,
                task_id=self.task_id,
                candidate_id=vid,
                parent_id=self.best_id if vid != self.best_id else None,
                state_transitions=["proposed", "scored", status],
                gates={k: "n/a" for k in ("G1", "G2", "G3", "G4", "G5")},
                semantic_delta=detail[:200],
                metrics=metrics,
                cost={"api_usd": cost, "gpu_seconds": gpu_seconds},
                asi_summary={
                    "bottleneck_class": (asi or {}).get("bottleneck_class"),
                    "hints_used": len((asi or {}).get("hints") or []),
                },
            ),
        )
        return vid
