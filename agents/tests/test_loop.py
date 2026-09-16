"""C1 acceptance (spec T6): 20 simulated iterations (10 improving, 10
regressing) -> committed sequence monotone non-decreasing; greedy tier logs
zero island/MAP-Elites activity; full loop against stub router/executor."""

import json
import random
import re
import subprocess
from pathlib import Path
from pdb import store

from agents.adapter import parse_llm_diff, ratchet_compare
from agents.loop import SearchLoop
from agents.proposer import FlagSpaceProposer

GATES5 = {
    k: {"status": "pass", "detail": "", "checked_at": "2026-09-11T00:00:00Z"}
    for k in ("G1", "G2", "G3", "G4", "G5")
}
SURFACE = {
    "kernel_tasks": {"whitelist_globs": ["kernels/**/*.py"]},
    "engine_tasks": {"launch_config_schema": {"forbidden_flags": []}},
    "forbidden_patterns": [],
}


def test_ratchet_monotone_over_20_simulated_iterations():
    rng = random.Random(7)
    bins = ["<1.0", ">=1.0", ">=1.05", ">=1.2", ">=1.5"]
    best, committed = "<1.0", []
    for i in range(20):
        proposal = rng.choice(bins)
        if ratchet_compare(proposal, best):
            best, _ = proposal, committed.append(proposal)
    assert committed == sorted(
        committed, key=lambda b: ["<1.0", ">=1.0", ">=1.05", ">=1.2", ">=1.5"].index(b)
    )


def test_parse_llm_diff():
    good = "thoughts...\n```diff\ndiff --git a/k.py b/k.py\n--- a/k.py\n+++ b/k.py\n@@ -1 +1 @@\n-x\n+y\n```\ntail"
    assert parse_llm_diff(good).startswith("diff --git")
    assert parse_llm_diff("```python\nprint(1)\n```") is None
    assert parse_llm_diff("no fences at all") is None


def _init_repo(repo: Path):
    repo.mkdir(parents=True)
    for cmd in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "t@example.com"],
        ["git", "config", "user.name", "t"],
    ):
        subprocess.run(cmd, cwd=repo, check=True)
    (repo / "kernels").mkdir()
    (repo / "kernels" / "k.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)


class StubRouter:
    """Scripted proposals: two good diffs, one gate-tripping fallback."""

    def __init__(self):
        self.calls = 0

    def route(self, task_type, payload, **kw):
        if task_type != "generate":  # semantic_delta & friends: static reply
            return {
                "response": "replaced constant with tuned value",
                "tier_used": 4,
                "cost_usd": 0.0,
            }
        self.calls += 1
        diffs = [
            "```diff\ndiff --git a/kernels/k.py b/kernels/k.py\n--- a/kernels/k.py\n+++ b/kernels/k.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n```",
            # chained bases: it2 applies on top of kept it1 (x = 2)
            "```diff\ndiff --git a/kernels/k.py b/kernels/k.py\n--- a/kernels/k.py\n+++ b/kernels/k.py\n@@ -1 +1 @@\n-x = 2\n+x = 3\n```",
            "```diff\ndiff --git a/kernels/k.py b/kernels/k.py\n--- a/kernels/k.py\n+++ b/kernels/k.py\n@@ -1 +1 @@\n-x = 1\n+y = torch.matmul(a, b)\n```",
        ]
        text = diffs[min(self.calls - 1, len(diffs) - 1)]
        return {"response": text, "tier_used": 2, "cost_usd": 0.0}


class StubExecutor:
    def __init__(self, speedups):
        self.speedups = speedups
        self.i = 0

    def run(self, cid, wt, task):
        sp = self.speedups[min(self.i, len(self.speedups) - 1)]
        self.i += 1
        return {
            "candidate_id": cid,
            "wall_s": 1.0,
            "cost_usd": 0.01,
            "harness_result": {
                # p50_ms: the kernel harness always emits it (fair_timing),
                # and the Task 5.3a ingest validator rejects any timing
                # block without it
                "timing": {"speedup_vs_baseline": sp, "p50_ms": 4.5},
                "correctness": {"passed_shapes": 5, "total_shapes": 5},
                "flags": {"fallback_detected": False},
                "hw_fingerprint": {"hostname": "test"},
            },
        }


def test_full_loop_commits_ratchets_and_records(tmp_path, capsys):
    import yaml

    repo = tmp_path / "repo"
    _init_repo(repo)
    conn = store.connect(tmp_path / "v.db")
    surface = yaml.safe_load((Path.cwd() / "config" / "modification_surface.yaml").read_text())

    loop = SearchLoop(
        repo=repo,
        executor=StubExecutor([1.3, 0.9, 1.1]),
        router=StubRouter(),
        conn=conn,
        surface=surface,
        task_id="tk",
        root=tmp_path,
        parent_content="x = 1",
    )
    out = loop.run(3)
    assert out["best_bin"] == ">=1.2"  # iter1 committed 1.3x
    rows = [dict(r) for r in conn.execute("SELECT status, score_bin FROM variants")]
    assert [r["status"] for r in rows] == ["committed", "rejected", "rejected"]
    assert [r["score_bin"] for r in rows] == [">=1.2", "<1.0", None]  # 3rd = G1 reject

    log = [
        json.loads(l)
        for l in (tmp_path / "observability/iterations.jsonl").read_text().splitlines()
    ]
    assert len(log) == 3 and set(log[0]) >= {"gates", "state_transitions", "semantic_delta"}

    # greedy tier: no island migration / MAP-Elites output anywhere
    captured = capsys.readouterr().out + capsys.readouterr().err
    assert not re.search(r"island|map.?elites", captured, re.IGNORECASE)


def test_g1_rejection_recorded(tmp_path):
    import yaml

    repo = tmp_path / "repo"
    _init_repo(repo)
    conn = store.connect(tmp_path / "v.db")
    surface = yaml.safe_load((Path.cwd() / "config" / "modification_surface.yaml").read_text())
    router = StubRouter()
    router.calls = 2  # third scripted diff trips the torch-fallback pattern
    loop = SearchLoop(
        repo=repo,
        executor=StubExecutor([1.3]),
        router=router,
        conn=conn,
        surface=surface,
        task_id="tg",
        root=tmp_path,
        parent_content="x = 1",
    )
    loop.run(1)
    row = dict(conn.execute("SELECT status, semantic_delta FROM variants").fetchone())
    assert row["status"] == "rejected"
    assert "fallback" in row["semantic_delta"]
    audit = list((tmp_path / "observability").glob("audit-*.log"))
    assert audit and "gate_reject" in audit[0].read_text()


def test_candidate_ids_are_run_scoped(tmp_path):
    """D10 (owner decision 2026-09-15): candidate ids carry a per-run scope
    so out/<cid> dirs, ledger rows, and iterations.jsonl ids cannot collide
    across runs of the same task (P6: R2's out/ overwrote R1's it1–it7;
    some ledger candidate_ids appeared 11x). Format {task_id}-{scope}-it{N}
    keeps task_id the leading component — DB grouping by variants.task_id
    (ar audit, saturation check) is unaffected."""
    import yaml

    repo = tmp_path / "repo"
    _init_repo(repo)
    conn = store.connect(tmp_path / "v.db")
    surface = yaml.safe_load((Path.cwd() / "config" / "modification_surface.yaml").read_text())
    seen = []

    class CaptureRouter(StubRouter):
        def route(self, task_type, payload, **kw):
            if task_type == "generate":
                seen.append(kw.get("candidate_id"))
            return super().route(task_type, payload, **kw)

    ids = set()
    for _ in range(2):  # two runs of the same task
        loop = SearchLoop(
            repo=repo,
            executor=StubExecutor([1.3]),
            router=CaptureRouter(),
            conn=conn,
            surface=surface,
            task_id="tk",
            root=tmp_path,
            parent_content="x = 1",
        )
        loop.run(1)
        ids.add(seen[-1])

    assert len(ids) == 2  # it1 of run A != it1 of run B — no more collisions
    for cid in ids:
        assert cid.startswith("tk-")
        assert re.fullmatch(r"tk-[0-9a-f]{8}-it1", cid), cid


class EngineStubExecutor(StubExecutor):
    """Engine-shaped harness results: the frozen protocol (Task 5.3a)
    rejects an engine-kind result without the paired seeds."""

    def run(self, cid, wt, task):
        m = super().run(cid, wt, task)
        m["harness_result"]["seeds"] = [101, 202]
        return m


# --- B4 (2026-09-15): chaining x flag-space fix ----------------------------
#
# B3 root cause: post-b219e3e the loop advances the apply base to each kept
# candidate, but FlagSpaceProposer diffs are anchored at the task's INITIAL
# launch_config — after the first keep every overlapping hunk apply-rejects
# (B3 budget-12: 11/11 rejects, 1/12 usable). Fix (option a): engine-kind
# (flag-space) tasks keep applying at HEAD — the M1 corpus semantics; kernel
# chaining stays byte-identical to b219e3e.

B4_CFG = "experiments/sglang_sched_pilot/launch_config.yaml"
B4_BASE_TEXT = "# base\nspeculative_algorithm: none\nspeculative_num_steps: 2\n"
B4_SURFACE = {
    "kernel_tasks": {"whitelist_globs": ["experiments/**"]},
    "engine_tasks": {"whitelist_globs": ["experiments/**"]},
    "forbidden_patterns": [],
}


def _init_repo_with_config(repo: Path):
    repo.mkdir(parents=True)
    for cmd in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "t@example.com"],
        ["git", "config", "user.name", "t"],
    ):
        subprocess.run(cmd, cwd=repo, check=True)
    cfg = repo / B4_CFG
    cfg.parent.mkdir(parents=True)
    cfg.write_text(B4_BASE_TEXT)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)


def test_flagspace_diffs_apply_after_first_keep_b4(tmp_path):
    """The exact B3 failure as a regression test: a kept flag-space
    iteration must NOT chain the apply base — the next base-anchored diff
    (overlapping hunks) applies cleanly at HEAD instead of rejecting."""
    repo = tmp_path / "repo"
    _init_repo_with_config(repo)
    conn = store.connect(tmp_path / "v.db")
    proposer = FlagSpaceProposer(
        {
            "search_space": {
                "speculative_algorithm": ["none", "NGRAM"],
                "speculative_num_steps": [2, 3, 4],
            }
        },
        repo / B4_CFG,
        seed=0,  # it1 and it2 both sample NGRAM/3 -> identical base-anchored
        config_relpath=B4_CFG,  # diffs; under chaining it2 would reject
    )
    loop = SearchLoop(
        repo=repo,
        executor=EngineStubExecutor([1.3, 1.3]),  # both keep: it2 runs post-keep
        router=proposer,
        conn=conn,
        surface=B4_SURFACE,
        task_id="sglang_sched_pilot",
        kind="engine",
        root=tmp_path,
    )
    loop.run(2)
    rows = [dict(r) for r in conn.execute("SELECT status, diff FROM variants ORDER BY id")]
    assert [r["status"] for r in rows] == ["committed", "committed"]  # no apply-reject
    for r in rows:  # both diffs anchored at the task BASE text (2 lines gone)
        assert "-speculative_algorithm: none" in r["diff"]
        assert "-speculative_num_steps: 2" in r["diff"]
    assert loop.base_commit == "HEAD"  # the chain-head advance was skipped
    assert loop.parent_content == ""  # no prompt-context hill-climb either


def test_kernel_chaining_sequence_pinned_b4(tmp_path):
    """B4 pin: kernel-task chaining (b219e3e) is byte-identical —
    propose -> keep -> the kept candidate is committed, base_commit
    advances to it, and the next scripted diff applies on top of it."""
    import yaml

    repo = tmp_path / "repo"
    _init_repo(repo)  # kernels/k.py = "x = 1\n"
    conn = store.connect(tmp_path / "v.db")
    surface = yaml.safe_load((Path.cwd() / "config" / "modification_surface.yaml").read_text())
    loop = SearchLoop(
        repo=repo,
        executor=StubExecutor([1.3, 1.3]),
        router=StubRouter(),  # it1: x=1->2, it2: x=2->3 (chained context)
        conn=conn,
        surface=surface,
        task_id="tk",
        kind="kernel",
        root=tmp_path,
        parent_content="x = 1",
    )
    loop.step()  # keep 1
    assert loop.base_commit != "HEAD"
    blob = subprocess.run(
        ["git", "-C", str(repo), "show", f"{loop.base_commit}:kernels/k.py"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert blob == "x = 2\n"  # apply base IS the kept content, byte-identical
    assert loop.parent_content == "x = 2\n"  # prompt context hill-climbed
    subj = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%s", loop.base_commit],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert subj == f"kept candidate {loop.best_id}"
    loop.step()  # it2's x=2->x=3 diff applies ONLY on the chained base
    rows = [r["status"] for r in conn.execute("SELECT status FROM variants ORDER BY id")]
    assert rows == ["committed", "committed"]
    assert loop.base_commit != "HEAD"


class ConfigDiffRouter:
    """One scripted launch_config diff (base 2 -> 3), identical for every
    loop — only the SearchLoop kind differs across the two runs."""

    def route(self, task_type, payload, **kw):
        if task_type != "generate":
            return {"response": "tuned speculative steps", "tier_used": 4, "cost_usd": 0.0}
        return {
            "response": (
                "```diff\n"
                f"diff --git a/{B4_CFG} b/{B4_CFG}\n"
                f"--- a/{B4_CFG}\n+++ b/{B4_CFG}\n"
                "@@ -3 +3 @@\n"
                "-speculative_num_steps: 2\n"
                "+speculative_num_steps: 3\n```"
            ),
            "tier_used": 2,
            "cost_usd": 0.0,
        }


def test_chain_advance_discriminates_on_kind_b4(tmp_path):
    """Mixed-kind discrimination: same repo, same scripted diff, same
    executor — kernel keeps the b219e3e chain advance, engine (flag-space)
    stays base-anchored at HEAD."""
    repo = tmp_path / "repo"
    _init_repo_with_config(repo)
    conn = store.connect(tmp_path / "v.db")
    loops = {}
    for kind in ("kernel", "engine"):
        loop = SearchLoop(
            repo=repo,
            executor=(
                EngineStubExecutor([1.3]) if kind == "engine" else StubExecutor([1.3])
            ),  # keep on the first iteration
            router=ConfigDiffRouter(),
            conn=conn,
            surface=B4_SURFACE,
            task_id="tm",
            kind=kind,
            root=tmp_path / kind,  # separate observability roots
        )
        loop.run(1)
        loops[kind] = loop
    assert loops["kernel"].base_commit != "HEAD"  # b219e3e chaining intact
    assert loops["kernel"].parent_content == (
        "# base\nspeculative_algorithm: none\nspeculative_num_steps: 3\n"
    )
    assert loops["engine"].base_commit == "HEAD"  # flag-space: no chaining
    assert loops["engine"].parent_content == ""
