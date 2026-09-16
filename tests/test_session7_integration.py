"""Session 7 tests: kernel-kind executor, D3c profile-on-keep, real
llm_queries/cost from the ledger, parent-content hill climbing."""

import json
from pdb import store
from types import SimpleNamespace

from agents.loop import SearchLoop
from orchestrator.executor import KERNEL_IMAGE, SSHExecutor, build_run_command
from router.ledger import Ledger
from router.route import Router

CFG = {
    "budgets": {
        "per_task_usd": {"warn": 1.20, "hard_stop": 2.40},
        "per_session_usd": {"hard_stop": 15.00},
    },
    "routing": {
        "l2_model": {"endpoint": "http://stub:1/v1", "name": "stub-q4"},
        "l4_model": {"provider": "anthropic", "name": "stub-l4"},
    },
}


# --- executor: kernel kind + profile() ---------------------------------


def test_kernel_run_command_uses_kernel_bench_and_candidate_image():
    cmd = build_run_command(
        "dgx-spark-1",
        "autoserv/worktrees/c1",
        "gelu_tune",
        300,
        KERNEL_IMAGE,
        harness="kernel_bench.py",
    )
    assert "harness/kernel_bench.py" in cmd
    assert "ar-candidate:latest" in cmd
    assert "timeout 300" in cmd


def test_kernel_executor_selects_candidate_image():
    ex = SSHExecutor("b", "gelu_tune", kind="kernel")
    assert ex.image == KERNEL_IMAGE
    ex2 = SSHExecutor("b", "spec_decode_pilot")
    assert ex2.image == "ar-engine:vllm"  # engine default unchanged


def test_profile_command_carries_ncu_caps():
    """D3c + protocol-notes: SYS_ADMIN + seccomp=unconfined are load-bearing."""
    seen = {"cmds": []}

    def fake_runner(argv, **kw):
        seen["cmds"].append(" ".join(str(a) for a in argv))
        return SimpleNamespace(returncode=0, stdout='"ID","Kernel Name"\nrow', stderr="")

    ex = SSHExecutor("b", "gelu_tune", kind="kernel", runner=fake_runner)
    csv = ex.profile("c1", "/tmp/wt-c1")
    assert csv.startswith('"ID"')
    ncu_cmds = [c for c in seen["cmds"] if "ncu" in c and "profile_candidate" in c]
    assert len(ncu_cmds) == 1
    cmd = ncu_cmds[0]
    assert "--cap-add=SYS_ADMIN" in cmd and "seccomp=unconfined" in cmd
    assert "--set detailed" in cmd and "--page raw" in cmd
    assert "profile_candidate.py --task gelu_tune" in cmd


def test_profile_failure_returns_none_never_raises(capsys):
    def fake_runner(argv, **kw):
        if argv[0] == "rsync":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="ERR_NVGPUCTRPERM")

    ex = SSHExecutor("b", "gelu_tune", kind="kernel", runner=fake_runner)
    assert ex.profile("c1", "/tmp/wt-c1") is None  # NCU fault: degrade, never raise
    assert "NCU exited rc=1" in capsys.readouterr().out  # D2: reason is visible


# --- loop: profile-on-keep, ledger-backed queries/cost, hill climbing ---


class FakeRouter:
    """Router-shaped proposer with a real Ledger: generate -> fenced diff,
    semantic_delta -> one line; L2 unused."""

    def __init__(self, tmp_path, responses):
        self.ledger = Ledger(tmp_path / "ledger.jsonl")
        self.responses = responses  # {task_type: text}

    def route(self, task_type, payload, max_tier=4, *, candidate_id, task_id, **kw):
        # **kw absorbs D1 pass-throughs (max_tokens) — the double stays
        # signature-compatible with agents.adapter.propose callers
        text = self.responses.get(task_type)
        if text is None:
            return {"response": None, "tier_used": 0, "cost_usd": 0.0, "error": "l4_unavailable"}
        if task_type in ("generate", "semantic_delta"):
            self.ledger.append(
                candidate_id=candidate_id,
                task_id=task_id,
                task_type=task_type,
                tier=4,
                model="stub-l4",
                tokens_in=100,
                tokens_out=50,
                cost_usd=0.021,
            )
        return {"response": text, "tier_used": 4, "cost_usd": None}


DIFF = (
    "diff --git a/experiments/gelu_tune/task.py b/experiments/gelu_tune/task.py\n"
    "--- a/experiments/gelu_tune/task.py\n"
    "+++ b/experiments/gelu_tune/task.py\n"
    "@@ -1,3 +1,4 @@\n"
    "+# tuned candidate\n"
    " import torch\n"
)


class FakeExecutor:
    def __init__(self):
        self.profiled = []

    def run(self, cid, wt, task):
        return {
            "harness_result": {
                "timing": {"speedup_vs_baseline": 1.2, "p50_ms": 1.0},
                "hw_fingerprint": {"host": "h"},
            }
        }

    def profile(self, cid, worktree, timeout_s=600):
        self.profiled.append(cid)
        header = (
            '"ID","Process ID","Process Name","Host Name","Kernel Name","Context",'
            '"Stream","Block Size","Grid Size","Device","CC",'
            '"gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed",'
            '"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",'
            '"lts__throughput.avg.pct_of_peak_sustained_elapsed",'
            '"sm__memory_throughput.avg.pct_of_peak_sustained_elapsed",'
            '"sm__warps_active.avg.pct_of_peak_sustained_active"'
        )
        units = '"","","","","","","","","","","","ns","%","%","%","%","%"'
        meta = (
            '"1","9","p","h","gelu_kernel","1","7","256 x 1 x 1","64 x 1 x 1","NVIDIA GB10","12.1"'
        )
        row = f'{meta},"42000","85.0","40.0","39.0","30.0","55.0"'
        return header + "\n" + units + "\n" + row + "\n"


def run_loop(tmp_path, monkeypatch, *, asi_enabled=True, speedup=1.2):

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    router = FakeRouter(
        tmp_path,
        {
            "generate": f"```diff\n{DIFF}\n```",
            "semantic_delta": '"replaced naive gelu with fused kernel"',
        },
    )
    router.responses  # noqa: B018
    FakeExecutor.run  # noqa: B018
    executor = FakeExecutor()
    executor.run = lambda cid, wt, task, _s=speedup: {
        "harness_result": {
            "timing": {"speedup_vs_baseline": _s, "p50_ms": 1.0},
            "hw_fingerprint": {"host": "h"},
        }
    }
    conn = store.connect(tmp_path / "v.db")
    loop = SearchLoop(
        repo=tmp_path,
        executor=executor,
        router=router,
        conn=conn,
        surface={},
        task_id="gelu_tune",
        kind="kernel",
        root=tmp_path,
        asi_enabled=asi_enabled,
    )
    return loop, executor, router, conn


def test_keep_profiles_builds_asi_records_real_queries(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agents.loop.check_g1_static", lambda d, k, s: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.check_g2_runtime", lambda m: SimpleNamespace(status="pass"))
    monkeypatch.setattr(
        "agents.loop.check_g3_correctness", lambda m: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.apply_diff", lambda *a, **k: tmp_path / "wt")
    (tmp_path / "wt").mkdir()
    (tmp_path / "wt" / "experiments").mkdir()
    (tmp_path / "wt" / "experiments" / "gelu_tune").mkdir()
    (tmp_path / "wt" / "experiments" / "gelu_tune" / "task.py").write_text(
        "# kept candidate\nimport torch\n"
    )
    monkeypatch.setattr("agents.loop.cleanup", lambda *a, **k: None)

    loop, executor, _router, conn = run_loop(tmp_path, monkeypatch)
    loop.step()

    # D10: run-scoped ids ({task}-{scope}-it{N}) — unique across runs
    assert executor.profiled == [f"gelu_tune-{loop.run_scope}-it1"]  # D3c: keep => profile
    row = conn.execute(
        "SELECT asi, llm_queries, cost_usd, semantic_delta, status "
        "FROM variants WHERE task_id='gelu_tune'"
    ).fetchone()
    asi = json.loads(row["asi"])
    assert asi["source"] == "ncu"
    assert asi["bottleneck_class"] == "compute-bound"  # SM 85% > mem 40%
    assert row["llm_queries"] == 2  # generate + semantic_delta, from ledger
    assert abs(row["cost_usd"] - 0.042) < 1e-9  # generate + semantic_delta
    assert row["status"] == "committed"
    assert "fused kernel" in row["semantic_delta"]  # L4 delta, not the bin
    assert loop.parent_content.startswith("# kept candidate")  # hill climbing


def test_rejected_candidates_are_never_profiled(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agents.loop.check_g1_static", lambda d, k, s: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.check_g2_runtime", lambda m: SimpleNamespace(status="pass"))
    monkeypatch.setattr(
        "agents.loop.check_g3_correctness", lambda m: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.apply_diff", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr("agents.loop.cleanup", lambda *a, **k: None)
    loop, executor, _router, _conn = run_loop(tmp_path, monkeypatch, speedup=0.9)
    loop.best_bin = ">=1.0"  # incumbent beats "<1.0" -> this one rejects
    loop.step()
    assert executor.profiled == []  # 0.9x rejects: no NCU (D3c)
    assert loop.best_bin == ">=1.0"  # incumbent untouched by the reject


def test_ablation_off_disables_profiling_and_asi(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agents.loop.check_g1_static", lambda d, k, s: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.check_g2_runtime", lambda m: SimpleNamespace(status="pass"))
    monkeypatch.setattr(
        "agents.loop.check_g3_correctness", lambda m: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.apply_diff", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr("agents.loop.cleanup", lambda *a, **k: None)
    loop, executor, _r, conn = run_loop(tmp_path, monkeypatch, asi_enabled=False)
    loop.step()
    assert executor.profiled == []  # no NCU when asi off
    row = conn.execute("SELECT asi FROM variants WHERE task_id='gelu_tune'").fetchone()
    assert row["asi"] is None  # AD5 scalar mode


def test_kernel_router_route_shape_is_loop_compatible(tmp_path):
    """The real Router satisfies the same interface FakeRouter mimics."""
    ledger = Ledger(tmp_path / "l.jsonl")
    r = Router(
        CFG,
        ledger,
        post=lambda u, h, b: {
            "content": [{"type": "text", "text": f"```diff\n{DIFF}\n```"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )
    import os

    os.environ["ANTHROPIC_API_KEY"] = "k"
    out = r.route("generate", "prompt", candidate_id="c", task_id="t")
    assert out["tier_used"] == 4
    assert ledger.records()[0]["task_type"] == "generate"


def test_asi_feeds_the_next_proposal(tmp_path, monkeypatch):
    """C4 -> C1: a keep's ASI prompt-projection becomes iteration N+1's
    evaluator feedback (the text gradient — the mechanism the M11 A/B
    toggles)."""
    monkeypatch.setattr(
        "agents.loop.check_g1_static", lambda d, k, s: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.check_g2_runtime", lambda m: SimpleNamespace(status="pass"))
    monkeypatch.setattr(
        "agents.loop.check_g3_correctness", lambda m: SimpleNamespace(status="pass")
    )
    monkeypatch.setattr("agents.loop.apply_diff", lambda *a, **k: tmp_path / "wt")
    monkeypatch.setattr("agents.loop.cleanup", lambda *a, **k: None)
    seen_prompts = []

    class PromptCapture(FakeRouter):
        def route(self, task_type, payload, max_tier=4, *, candidate_id, task_id, **kw):
            if task_type == "generate":
                seen_prompts.append(payload)
            return super().route(
                task_type, payload, max_tier, candidate_id=candidate_id, task_id=task_id, **kw
            )

    router = PromptCapture(
        tmp_path, {"generate": f"```diff\n{DIFF}\n```", "semantic_delta": '"tuned"'}
    )

    class ProfileExecutor(FakeExecutor):
        def run(self, cid, wt, task, _s=1.2):
            return {
                "harness_result": {
                    "timing": {"speedup_vs_baseline": 1.2, "p50_ms": 1.0},
                    "hw_fingerprint": {"host": "h"},
                }
            }

    conn = store.connect(tmp_path / "v.db")
    loop = SearchLoop(
        repo=tmp_path,
        executor=ProfileExecutor(),
        router=router,
        conn=conn,
        surface={},
        task_id="t",
        kind="kernel",
        root=tmp_path,
    )
    assert loop.last_asi_prompt == ""
    loop.step()
    assert "bottleneck=" in loop.last_asi_prompt  # it1's keep produced ASI
    loop.step()
    assert loop.last_asi_prompt in seen_prompts[-1]  # it2's prompt carries it


# --- P5 fix (b): the full keep path through the REAL executor ------------

NCU_CSV = (
    '"ID","Process ID","Process Name","Host Name","Kernel Name","Context",'
    '"Stream","Block Size","Grid Size","Device","CC",'
    '"gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed",'
    '"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"lts__throughput.avg.pct_of_peak_sustained_elapsed",'
    '"sm__memory_throughput.avg.pct_of_peak_sustained_elapsed",'
    '"sm__warps_active.avg.pct_of_peak_sustained_active"\n'
    '"","","","","","","","","","","","ns","%","%","%","%","%"\n'
    '"1","9","p","h","gelu_kernel","1","7","256 x 1 x 1","64 x 1 x 1","NVIDIA GB10","12.1"'
    ',"42000","85.0","40.0","39.0","30.0","55.0"\n'
)


class RecordingTransport:
    """Mocked ssh/docker layer under the REAL SSHExecutor (P5): records
    every dispatched argv — ssh and rsync alike — in order; answers the
    pre-flights, the bench container, and the NCU run."""

    def __init__(self, ncu_stdout: str = NCU_CSV):
        self.commands: list[str] = []
        self.ncu_stdout = ncu_stdout

    def __call__(self, argv, **kw):
        import subprocess

        self.commands.append(" ".join(str(a) for a in argv))
        full = self.commands[-1]
        if "nvidia-smi" in full:
            return subprocess.CompletedProcess(argv, 0, stdout="0\n0\n", stderr="")
        if "ncu" in full and "profile_candidate" in full:
            return subprocess.CompletedProcess(argv, 0, stdout=self.ncu_stdout, stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def real_executor_loop(tmp_path, monkeypatch, transport, *, speedup=1.2, asi_enabled=True):
    """SearchLoop around a real SSHExecutor: only the ssh/docker transport
    is faked; _collect is stubbed to inject the harness result (the mock
    boundary is the transport, per P5)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    router = FakeRouter(
        tmp_path,
        {"generate": f"```diff\n{DIFF}\n```", "semantic_delta": '"replaced with fused kernel"'},
    )
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=transport)
    # preset the baseline so run()'s injection yields speedup = baseline/p50
    ex.baseline_ms = speedup
    monkeypatch.setattr(
        ex,
        "_collect",
        lambda cid, rwt: {
            "harness_result": {
                "timing": {"speedup_vs_baseline": speedup, "p50_ms": 1.0},
                "hw_fingerprint": {"host": "h"},
            }
        },
    )
    conn = store.connect(tmp_path / "v.db")
    loop = SearchLoop(
        repo=tmp_path,
        executor=ex,
        router=router,
        conn=conn,
        surface={},
        task_id="gelu_tune",
        kind="kernel",
        root=tmp_path,
        asi_enabled=asi_enabled,
    )
    for gate in ("check_g1_static", "check_g2_runtime", "check_g3_correctness"):
        monkeypatch.setattr(
            f"agents.loop.{gate}", lambda *a, _g=gate: SimpleNamespace(status="pass")
        )
    monkeypatch.setattr("agents.loop.apply_diff", lambda *a, **k: tmp_path / "wt")
    wt = tmp_path / "wt"
    (wt / "experiments/gelu_tune").mkdir(parents=True)
    (wt / "experiments/gelu_tune/task.py").write_text("# kept candidate\nimport torch\n")
    monkeypatch.setattr("agents.loop.cleanup", lambda *a, **k: None)
    return loop, ex, conn


def test_keep_step_orders_delete_restage_mount_tailclean(tmp_path, monkeypatch):
    """P5 (i)+(ii) at the loop level: one keep through the real executor —
    run() H2 delete -> profile() re-stage rsync -> NCU docker mount ->
    profile() H2 tail clean — and the DB row carries non-NULL asi (the
    mock-boundary analogue of P6's first-keep checkpoint)."""
    t = RecordingTransport()
    loop, _ex, conn = real_executor_loop(tmp_path, monkeypatch, t, speedup=1.2)
    loop.step()
    cmds = t.commands
    cid = f"gelu_tune-{loop.run_scope}-it1"  # D10: run-scoped candidate id
    stages = [
        i
        for i, c in enumerate(cmds)
        if c.startswith("rsync -a") and c.endswith(f":autoserv/worktrees/{cid}/")
    ]
    mounts = [i for i, c in enumerate(cmds) if "ncu" in c and "profile_candidate.py" in c]
    deletes = [i for i, c in enumerate(cmds) if "-delete" in c and cid in c]
    assert len(stages) == 2, "run() stage + profile() re-stage"
    assert len(deletes) == 2, "run() H2 tail + profile() H2 tail"
    assert len(mounts) == 1
    assert deletes[0] < stages[1] < mounts[0] < deletes[1], (
        "ordering must be: delete -> re-stage -> NCU mount -> tail clean"
    )
    row = conn.execute("SELECT asi, status FROM variants WHERE task_id='gelu_tune'").fetchone()
    assert row["status"] == "committed"
    assert row["asi"] is not None  # the c28a618 regression, closed
    asi = json.loads(row["asi"])
    assert asi["source"] == "ncu" and asi["bottleneck_class"] == "compute-bound"
    assert "bottleneck=" in loop.last_asi_prompt
    it = json.loads((tmp_path / "observability/iterations.jsonl").read_text().splitlines()[0])
    assert it["asi_summary"]["bottleneck_class"] is not None


def test_reject_step_never_restages_and_leaves_no_worktree(tmp_path, monkeypatch):
    """P5 (iii) at the loop level: a reject never re-stages — run()'s H2
    delete is the FINAL remote-worktree touch and no NCU mount is issued."""
    t = RecordingTransport()
    loop, _ex, conn = real_executor_loop(tmp_path, monkeypatch, t, speedup=0.9)
    loop.best_bin = ">=1.0"  # incumbent beats the 0.9x candidate -> reject
    loop.step()
    cmds = t.commands
    cid = f"gelu_tune-{loop.run_scope}-it1"  # D10: run-scoped candidate id
    stages = [
        c for c in cmds if c.startswith("rsync -a") and c.endswith(f":autoserv/worktrees/{cid}/")
    ]
    assert len(stages) == 1, "run()'s stage only — no profile() re-stage on reject"
    assert not [c for c in cmds if "ncu" in c and "profile_candidate" in c]
    wt_touches = [c for c in cmds if f"autoserv/worktrees/{cid}" in c]
    assert wt_touches and "-delete" in wt_touches[-1], (
        f"H2 delete must be the final worktree touch: {wt_touches[-1]}"
    )
    row = conn.execute("SELECT asi, status FROM variants WHERE task_id='gelu_tune'").fetchone()
    assert row["status"] == "rejected" and row["asi"] is None
