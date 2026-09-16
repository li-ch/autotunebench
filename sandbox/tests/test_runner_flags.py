"""D9 (owner decision 2026-09-15): the runner's docker flag set shares the
executor's proven core (orchestrator.docker) and must never regain a
noexec tmpfs. Evidence: IP1-eval-variance.md — the pre-D9 runner flags
(--tmpfs /tmp:rw,size=8g ...) failed 14/14 Triton-JIT probe tasks with
"ImportError: failed to map segment" while the executor pattern ran
53/53. These tests pin both sides so the paths cannot drift apart."""

import subprocess

from orchestrator.docker import CONTAINER_FLAG_CORE, shell_flag_core
from orchestrator.executor import build_run_command
from sandbox import runner


def _docker_argv(monkeypatch, tmp_path):
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = runner.run_candidate(
        worktree_path=str(tmp_path),
        eval_entry=["python3", "eval.py"],
        timebox_s=60,
        candidate_id="d9-pin",
        eval_dir=str(tmp_path / "eval"),
        datasets_dir=str(tmp_path / "datasets"),
        env_blacklist=[],
        lock_path=str(tmp_path / "bench.lock"),
    )
    assert cmds, "run_candidate must dispatch a docker command"
    return cmds[0], result


def test_run_candidate_uses_shared_executor_flag_core(monkeypatch, tmp_path):
    docker, result = _docker_argv(monkeypatch, tmp_path)
    assert result["exit_code"] == 0
    assert docker[:3] == ["docker", "run", "--rm"]
    assert docker[3 : 3 + len(CONTAINER_FLAG_CORE)] == CONTAINER_FLAG_CORE
    # runner-specific additions that must survive the D9 realignment
    assert "ar.candidate=d9-pin" in docker  # _kill_residue scopes on it
    assert "--pids-limit" in docker and "--memory" in docker  # C2 caps


def test_run_candidate_has_no_noexec_tmpfs_or_readonly_rootfs(monkeypatch, tmp_path):
    """The D9 bug: docker --tmpfs is noexec by default, so Triton's JIT'd
    cuda_utils.so fails to map; --read-only (with no writable /tmp) hits
    the same wall. Neither flag may return."""
    docker, _ = _docker_argv(monkeypatch, tmp_path)
    assert "--tmpfs" not in docker
    assert "--read-only" not in docker
    assert docker[docker.index("--user") + 1] == "0:0"


def test_executor_command_carries_the_same_core():
    """Anti-drift: the executor's remote command embeds the shared core
    verbatim (as the sh fragment build_run_command dispatches)."""
    cmd = build_run_command(
        "dgx-spark-1", "autoserv/worktrees/c1", "gelu_tune", 300, "ar-candidate:latest"
    )
    assert shell_flag_core() in cmd
