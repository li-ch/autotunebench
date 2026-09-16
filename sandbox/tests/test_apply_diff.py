"""apply_diff / cleanup contract tests (spec C2): rejection before any GPU cost,
detached worktree isolation, idempotent cleanup. Docker-dependent paths are
verified live on the Spark boxes in Task 1.2."""

import subprocess
from pathlib import Path

import pytest

from sandbox.runner import CandidateRejected, apply_diff, cleanup


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "kernels").mkdir()
    (repo / "kernels" / "k.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)


VALID_DIFF = """diff --git a/kernels/k.py b/kernels/k.py
--- a/kernels/k.py
+++ b/kernels/k.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


def test_invalid_diff_rejected_no_worktree_left(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    with pytest.raises(CandidateRejected):
        apply_diff("HEAD", "not-a-unified-diff", repo)
    wts = tmp_path / "worktrees"
    assert not wts.exists() or not any(wts.iterdir())


def test_valid_diff_applied_in_detached_worktree(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = apply_diff("HEAD", VALID_DIFF, repo)
    assert (Path(wt) / "kernels" / "k.py").read_text() == "x = 2\n"
    # the main tree must stay untouched (candidates never share state)
    assert (repo / "kernels" / "k.py").read_text() == "x = 1\n"
    cleanup("id", wt, repo)
    assert not Path(wt).exists()


def test_cleanup_idempotent(tmp_path):
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = apply_diff("HEAD", VALID_DIFF, repo)
    cleanup("id", wt, repo)
    cleanup("id", wt, repo)  # second call must not raise
