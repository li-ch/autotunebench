"""C2 sandbox runner: diff application, timeboxed candidate containers, cleanup.

Trust properties (spec C2): candidates run in --network=none containers
with read-only /eval, pids capped, hard timebox, and one timed candidate
per device via flock. Runs on the execution nodes, never on the Mac.

Container flags (D9, owner decision 2026-09-15): the runner shares the
executor's proven flag core (orchestrator.docker) — --user 0:0 and NO
--tmpfs. The pre-D9 set (--user 65534 --read-only --tmpfs /tmp:rw,size=8g
--cap-drop ALL) failed 14/14 IP1 probe tasks: docker mounts tmpfs noexec
by default, so Triton's JIT'd cuda_utils.so in
TRITON_CACHE_DIR=/tmp/... raised "ImportError: failed to map segment".
"""

from __future__ import annotations

import fcntl
import fnmatch
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from orchestrator.docker import CONTAINER_FLAG_CORE


class CandidateRejected(Exception):
    """Diff failed validation; no GPU timebox was consumed."""


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def assert_env_clean(env_blacklist: list[str]) -> None:
    hits = [n for pat in env_blacklist for n in os.environ if fnmatch.fnmatch(n, pat)]
    if hits:
        raise RuntimeError(f"env blacklist matched (would leak): {sorted(set(hits))}")


class BenchLock:
    """One timed candidate per device (spec C2 GPU-contention rule)."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.fd: int | None = None

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc) -> None:
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)
        self.fd = None


def apply_diff(base_commit: str, diff: str, repo: Path, worktrees_dir: Path | None = None) -> str:
    """Create a detached worktree at base_commit, validate, apply.

    Rejections happen before any GPU resource is touched (spec C2 contract).
    """
    candidate_id = uuid.uuid4().hex
    worktrees = worktrees_dir or (repo.parent / "worktrees")
    worktrees.mkdir(parents=True, exist_ok=True)
    wt = worktrees / candidate_id
    if diff and not diff.endswith("\n"):
        diff += "\n"  # git apply rejects a last hunk line without trailing NL
    p = subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), base_commit],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        raise CandidateRejected(p.stderr.strip())
    check = subprocess.run(
        # --recount: LLM diffs habitually miscount @@ hunk headers;
        # recount re-derives them from the hunk body while still requiring
        # the content itself to patch cleanly (2026-09-14 gelu_tune runs:
        # every "corrupt patch" reject was a count error, zero content errors)
        ["git", "apply", "--check", "--recount", "-"],
        cwd=wt,
        input=diff,
        text=True,
        capture_output=True,
    )
    if check.returncode != 0:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt)], cwd=repo, capture_output=True
        )
        raise CandidateRejected(check.stderr.strip())
    subprocess.run(["git", "apply", "--recount", "-"], cwd=wt, input=diff, text=True, check=True)
    return str(wt)


def _kill_residue(candidate_id: str) -> None:
    """Post-timeout enforcement (spec C2), scoped to OUR containers only.

    A blanket nvidia-smi pid sweep would kill unrelated GPU jobs that share
    the box (e.g. the owner's training runs) — never do that. Escalation is
    label-scoped: docker kill, then SIGKILL any container of ours that
    survived; other GPU processes are reported, not touched.
    """
    p = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label=ar.candidate={candidate_id}"],
        capture_output=True,
        text=True,
    )
    for cid in p.stdout.split():
        subprocess.run(["docker", "kill", cid], capture_output=True)
    time.sleep(5)
    p = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label=ar.candidate={candidate_id}"],
        capture_output=True,
        text=True,
    )
    for cid in p.stdout.split():
        subprocess.run(["docker", "kill", "--signal=KILL", cid], capture_output=True)
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if apps:
        print(
            f"WARNING: GPU processes present after cleanup (not ours, left untouched): {apps!r}",
            file=sys.stderr,
        )


def run_candidate(
    worktree_path: str,
    eval_entry: list[str],
    timebox_s: int,
    candidate_id: str,
    eval_dir: str,
    datasets_dir: str,
    env_blacklist: list[str],
    lock_path: str = "/var/lock/autoresearch-bench.lock",
    mem_limit: str = "100g",
    image: str = "ar-candidate:latest",
) -> dict:
    """Execute the eval entry inside a network-less container under a timebox.

    Returns the spec C2 result dict; harness_result is attached when the
    candidate wrote /workspace/out/result.json (the C3 contract).
    """
    assert_env_clean(env_blacklist)
    out_dir = Path(worktree_path) / "out"
    out_dir.mkdir(exist_ok=True)
    # the result sink stays world-writable so any container uid can write it
    out_dir.chmod(0o777)
    started = _utcnow()
    t0 = time.monotonic()
    cmd = [
        "docker",
        "run",
        "--rm",
        # D9: the shared executor core (orchestrator.docker) — one source
        # of truth for both dispatch paths. The flags it replaces broke
        # every Triton-JIT candidate: --tmpfs /tmp is noexec by default
        # (cuda_utils.so fails to map) and --read-only left no writable
        # /tmp for the JIT cache; --user is 0:0 per the proven executor
        # dispatch. Also dropped as unproven on this path: --cap-drop ALL,
        # --security-opt no-new-privileges. (The core's --entrypoint ""
        # matters here too: engine images carry ENTRYPOINT ["vllm","serve"]
        # while eval entries are argv.)
        *CONTAINER_FLAG_CORE,
        "--ipc=host",
        # C2 resource caps (kept from the original runner set)
        "--pids-limit",
        "512",
        "--memory",
        mem_limit,
        "--label",
        f"ar.candidate={candidate_id}",
        "-v",
        f"{worktree_path}:/workspace:rw",
        "-v",
        f"{eval_dir}:/eval:ro",
        "-v",
        f"{datasets_dir}:/datasets:ro",
        "-w",
        "/workspace",
        image,
        *eval_entry,
    ]
    exit_code, stdout, stderr, oom = 0, "", "", False
    try:
        with BenchLock(lock_path):
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timebox_s)
            exit_code, stdout, stderr = p.returncode, p.stdout, p.stderr
            oom = "out of memory" in stderr.lower() or "out of memory" in stdout.lower()
    except subprocess.TimeoutExpired as e:
        _kill_residue(candidate_id)
        exit_code = 124
        stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")

    result: dict = {
        "candidate_id": candidate_id,
        "exit_code": exit_code,
        "stdout": stdout[-20000:],
        "stderr": stderr[-20000:],
        "wall_s": round(time.monotonic() - t0, 3),
        "gpu_s": 0.0,  # filled by the orchestrator's nvidia-smi sampler (Task 2.3)
        "oom_killed": oom,
        "started_at": started,
        "ended_at": _utcnow(),
    }
    result_path = out_dir / "result.json"
    if result_path.exists():
        result["harness_result"] = json.loads(result_path.read_text())
    return result


def cleanup(candidate_id: str, worktree_path: str, repo: Path) -> None:
    """Idempotent and re-entrant (spec C2)."""
    subprocess.run(
        ["git", "worktree", "remove", "--force", worktree_path],
        cwd=repo,
        capture_output=True,
    )
