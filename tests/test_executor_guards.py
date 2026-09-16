"""Executor occupancy + loop failure-classification tests."""

from orchestrator.executor import SSHExecutor


class FakeRun:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        rc, out = self.outputs.pop(0)
        import subprocess

        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")


def test_box_quiet_allows_run():
    r = FakeRun([(0, "3\n0\n")])
    ex = SSHExecutor("dgx-spark-2", "t", runner=r)
    assert ex.box_quiet() is True


def test_box_busy_skips_execution():
    r = FakeRun([(0, "96\n1\n")])
    ex = SSHExecutor("dgx-spark-2", "t", runner=r)
    assert ex.box_quiet() is False

    # and run() short-circuits without any rsync/ssh dispatch
    class Boom:
        def __call__(self, *a, **k):
            raise AssertionError("must not dispatch when busy")

    ex2 = SSHExecutor("dgx-spark-2", "t", runner=FakeRun([(0, "96\n1\n")]))
    ex2._rsync = Boom()
    out = ex2.run("c1", "/tmp/wt")
    assert out.get("skipped", "").startswith("dgx-spark-2 busy")


def test_container_presence_counts_as_busy():
    r = FakeRun([(0, "0\n2\n")])
    assert SSHExecutor("b", "t", runner=r).box_quiet() is False


def test_unwritable_worktrees_raises_with_hint():
    # box quiet, but ~/autoserv/worktrees not writable (root-owned residue)
    r = FakeRun([(0, "3\n0\n"), (1, "")])
    ex = SSHExecutor("dgx-spark-2", "t", runner=r)
    try:
        ex.run("c1", "/tmp/wt")
    except RuntimeError as e:
        assert "worktrees not writable" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_rsync_failure_raises_not_silently():
    # the 2026-09-12 incident: silent rsync failure -> empty container mounts
    r = FakeRun([(0, "3\n0\n"), (0, ""), (23, "rsync: mkdir failed: Permission denied")])
    ex = SSHExecutor("dgx-spark-2", "t", runner=r)
    try:
        ex.run("c1", "/tmp/wt")
    except RuntimeError as e:
        assert "rsync" in str(e) and "rc=23" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_run_reports_wall_seconds():
    # quiet -> writable -> push-rsync ok -> ssh ok -> collect-rsync (absent, tolerated)
    import time

    class SlowSSH(FakeRun):
        def __call__(self, argv, **kw):
            if argv[:1] == ["ssh"] and "docker run" in " ".join(argv):
                time.sleep(0.005)
            return super().__call__(argv, **kw)

    r = SlowSSH([(0, "3\n0\n"), (0, ""), (0, ""), (0, ""), (23, "no result.json")])
    ex = SSHExecutor("dgx-spark-2", "t", runner=r)
    out = ex.run("c1", "/tmp/wt")
    assert out["wall_s"] > 0.0
    assert out["exit_code"] == 0


class RecordingRunner:
    """Records every ssh command; answers pre-flights and the bench."""

    def __init__(self):
        self.commands = []

    def __call__(self, argv, **kw):
        self.commands.append(" ".join(str(a) for a in argv))
        full = self.commands[-1]
        import subprocess

        if "nvidia-smi" in full:
            return subprocess.CompletedProcess(argv, 0, stdout="0\n0\n", stderr="")
        if "mkdir -p" in full or "test -w" in full:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def test_remote_worktree_cleaned_after_run(monkeypatch, tmp_path):
    """H2: run() deletes the remote worktree after collecting results."""
    r = RecordingRunner()
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=r)
    monkeypatch.setattr(ex, "box_quiet", lambda: True)
    monkeypatch.setattr(ex, "_worktrees_writable", lambda: True)
    monkeypatch.setattr(ex, "_rsync", lambda *a, **k: None)
    monkeypatch.setattr(ex, "_collect", lambda cid, rwt: {})
    ex.run("cid-h2", str(tmp_path))
    cleanup = [c for c in r.commands if "autoserv/worktrees/cid-h2" in c and "-delete" in c]
    assert cleanup, "remote worktree cleanup not invoked after run"


def test_remote_worktree_cleaned_after_profile(tmp_path):
    """H2: profile() also cleans the remote worktree (success and failure)."""

    r = RecordingRunner()
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=r)
    csv = ex.profile("cid-p", str(tmp_path), timeout_s=5)
    assert csv is None  # no CSV in stdout -> None, but cleanup still ran
    cleanup = [c for c in r.commands if "autoserv/worktrees/cid-p" in c and "-delete" in c]
    assert cleanup


# --- P5 fix (b): profile() re-stages the remote worktree before NCU ------


class SequenceRunner:
    """Mocked ssh/docker layer for the REAL _rsync path: records every
    dispatched argv (ssh and rsync alike) in order; answers the occupancy
    and writability pre-flights, the bench container, and the NCU run."""

    def __init__(self, ncu_stdout: str = ""):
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


def _wt_touches(cmds, cid):
    return [(i, c) for i, c in enumerate(cmds) if f"autoserv/worktrees/{cid}" in c]


def test_profile_restages_remote_wt_before_ncu_mount(tmp_path):
    """P5 (i): after run()'s H2 delete, profile() re-stages the remote
    worktree BEFORE the NCU docker mount (the c28a618 regression)."""
    r = SequenceRunner()
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=r)
    ex.run("cid-k", str(tmp_path))
    run_deletes = [i for i, c in _wt_touches(r.commands, "cid-k") if "-delete" in c]
    assert run_deletes, "run() must delete the remote worktree (H2, every path)"
    after_run = len(r.commands)

    ex.profile("cid-k", str(tmp_path), timeout_s=5)
    cmds = r.commands[after_run:]
    restage = [i for i, c in enumerate(cmds) if c.startswith("rsync") and "cid-k" in c]
    mount = [i for i, c in enumerate(cmds) if "ncu" in c and "profile_candidate.py" in c]
    assert restage and mount, "profile() must re-stage and mount"
    assert restage[0] < mount[0], "re-stage must precede the NCU mount"
    tail = [i for i, c in enumerate(cmds) if "-delete" in c and "cid-k" in c]
    assert tail and tail[0] > mount[0], "profile() tail-cleans the re-staged worktree"


def test_profile_restage_failure_leaves_no_residue(tmp_path):
    """P5: a failed re-stage (rsync rc!=0) degrades to None BEFORE any NCU
    mount and leaves no remote worktree behind (H2 holds on the new path)."""
    import subprocess

    class RestageFails(SequenceRunner):
        def __init__(self):
            super().__init__()
            self.local_stages = 0

        def __call__(self, argv, **kw):
            full = " ".join(str(a) for a in argv)
            if argv[0] == "rsync" and str(tmp_path) in full:
                self.local_stages += 1
                if self.local_stages > 1:  # run()'s stage ok; profile()'s re-stage fails
                    self.commands.append(full)
                    return subprocess.CompletedProcess(
                        argv, 23, stdout="", stderr="rsync: mkdir failed: Permission denied"
                    )
            return super().__call__(argv, **kw)

    r = RestageFails()
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=r)
    ex.run("cid-f", str(tmp_path))
    assert ex.profile("cid-f", str(tmp_path), timeout_s=5) is None
    assert not [c for c in r.commands if "ncu" in c and "profile_candidate" in c], (
        "no NCU mount may run after a failed re-stage"
    )
    touches = _wt_touches(r.commands, "cid-f")
    assert touches and "-delete" in touches[-1][1], (
        f"H2 delete must be the final remote-worktree touch: {touches[-1]}"
    )


def test_reject_path_delete_is_last_worktree_touch(tmp_path):
    """P5 (iii), executor side: a run() with no profile() following (the
    reject / --no-asi / profile-not-reached paths) ends with the H2 delete
    as the LAST remote-worktree touch — nothing re-stages it."""
    r = SequenceRunner()
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=r)
    ex.run("cid-r", str(tmp_path))
    touches = _wt_touches(r.commands, "cid-r")
    assert touches
    assert "-delete" in touches[-1][1], f"H2 delete must be the final worktree touch: {touches[-1]}"


# --- D2: no box_quiet() gate in profile(); degradation reasons logged -----


def test_profile_runs_even_when_box_not_quiet(tmp_path):
    """D2 (owner decision 2026-09-15): occupancy is proven at run() entry
    and the in-between GPU load is ours — profile() must NOT gate on
    box_quiet(). The pre-fix post-bench sampling race silently degraded
    every keep to no-ASI (P6, BLOCKED.md + addendum)."""

    class BusyBox(SequenceRunner):
        def __call__(self, argv, **kw):
            import subprocess

            full = " ".join(str(a) for a in argv)
            self.commands.append(full)
            if "nvidia-smi" in full:
                return subprocess.CompletedProcess(argv, 0, stdout="96\n1\n", stderr="")
            if "ncu" in full and "profile_candidate" in full:
                return subprocess.CompletedProcess(argv, 0, stdout=self.ncu_stdout, stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    r = BusyBox(ncu_stdout='"ID","Kernel Name"\nrow')
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=r)
    assert ex.box_quiet() is False  # the exact race condition that fired P6
    csv = ex.profile("cid-d2", str(tmp_path), timeout_s=5)
    assert csv is not None, "profile() must proceed regardless of occupancy"
    assert [c for c in r.commands if "ncu" in c and "profile_candidate.py" in c]


def test_profile_degradation_reasons_are_logged(tmp_path, capsys):
    """D2: every None path prints WHY (re-stage rsync failed / NCU exit
    code / no CSV parsed) — P6's log was empty of any profile trace."""
    import subprocess

    # (1) re-stage rsync failure
    class RestageFails(SequenceRunner):
        def __call__(self, argv, **kw):
            if argv[0] == "rsync":
                self.commands.append(" ".join(str(a) for a in argv))
                return subprocess.CompletedProcess(
                    argv, 23, stdout="", stderr="rsync: mkdir failed: Permission denied"
                )
            return super().__call__(argv, **kw)

    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=RestageFails())
    assert ex.profile("cid-l1", str(tmp_path), timeout_s=5) is None
    out = capsys.readouterr().out
    assert "cid-l1" in out and "profile degraded to None" in out
    assert "re-stage rsync failed" in out and "rc=23" in out

    # (2) NCU nonzero exit
    class NcuFails(SequenceRunner):
        def __call__(self, argv, **kw):
            full = " ".join(str(a) for a in argv)
            if "ncu" in full and "profile_candidate" in full:
                self.commands.append(full)
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="ERR_NVGPUCTRPERM")
            return super().__call__(argv, **kw)

    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=NcuFails())
    assert ex.profile("cid-l2", str(tmp_path), timeout_s=5) is None
    out = capsys.readouterr().out
    assert "cid-l2" in out and "NCU exited rc=1" in out and "ERR_NVGPUCTRPERM" in out

    # (3) NCU exits 0 but no CSV on stdout
    ex = SSHExecutor("dgx-spark-1", "gelu_tune", kind="kernel", runner=SequenceRunner(""))
    assert ex.profile("cid-l3", str(tmp_path), timeout_s=5) is None
    out = capsys.readouterr().out
    assert "cid-l3" in out and "no NCU CSV parsed" in out


# --- W1: box_quiet ssh failures degrade to skip+refund, not raise ---------


class RaisingRunner:
    """Transport that explodes like a real Mac<->box ssh outage:
    subprocess.TimeoutExpired (probe timeout) or OSError (connection
    refused / network unreachable). W1, B4 deviation 1: during scope
    d63e1a97 such an exception killed the run at 5/12 instead of
    pausing it."""

    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        raise self.exc


def _skip_refund_shape(runner):
    """run() under an unreachable box: EXACTLY {"skipped": ...} — the dict
    agents/loop.py (~217-222) refunds on (measurement.get("skipped") ->
    iteration -= 1, return before any _record: no variant recorded) — and
    nothing past the probe dispatched (no rsync, no bench ssh)."""
    ex = SSHExecutor("dgx-spark-1", "t", runner=runner)
    out = ex.run("c-w1", "/tmp/wt")
    assert out.get("skipped", "").startswith("dgx-spark-1 unreachable"), out
    assert set(out) == {"skipped"}, "nothing a caller could read as a measurement"
    assert len(runner.calls) == 1, "exactly one probe dispatch, then stop"


def test_box_quiet_ssh_timeout_skips_and_refunds():
    import subprocess

    assert (
        SSHExecutor(
            "dgx-spark-1",
            "t",
            runner=RaisingRunner(subprocess.TimeoutExpired(cmd="ssh", timeout=60)),
        ).box_quiet()
        is None
    )  # unknown, NOT busy and NOT an exception
    _skip_refund_shape(RaisingRunner(subprocess.TimeoutExpired(cmd="ssh", timeout=60)))


def test_box_quiet_ssh_oserror_skips_and_refunds():
    exc = OSError("ssh: connect to host dgx-spark-1 port 22: Operation timed out")
    assert SSHExecutor("dgx-spark-1", "t", runner=RaisingRunner(exc)).box_quiet() is None
    _skip_refund_shape(RaisingRunner(OSError("ssh: connect to host dgx-spark-1 port 22")))


def test_box_quiet_nonzero_returncode_still_fails_closed():
    # rc!=0 means the probe RAN and the box answered "not ours to claim":
    # unchanged False -> busy skip (fail-closed behavior is correct, W1
    # must not touch it)
    ex = SSHExecutor("dgx-spark-1", "t", runner=FakeRun([(255, "")]))
    assert ex.box_quiet() is False
    out = SSHExecutor("dgx-spark-1", "t", runner=FakeRun([(255, "")])).run("c-w1", "/tmp/wt")
    assert out.get("skipped", "").startswith("dgx-spark-1 busy"), out
