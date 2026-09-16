"""LocalExecutor: Mac-local dispatch for the MLX held-out path (Phase 6
Track C, C2a chunk 2; owner decision D6-9-A).

Implements the SSHExecutor.run contract for local execution — same result
envelope ({"skipped": reason} | {"harness_result": ...} + exit_code /
stderr / stdout / wall_s) and the same baseline-injection semantics, so a
caller can swap the two without branching. Differences are all on the
dispatch side and are recorded, not hidden:

  SSHExecutor (Spark box)              LocalExecutor (this Mac)
  -----------------------              ----------------------
  box_quiet(): nvidia-smi util +       no occupancy-probe analog exists for
  docker ps — skip when busy           the Apple GPU (powermetrics needs
                                       sudo); AC-power status is recorded
                                       best-effort via `pmset -g batt`
                                       (draining battery = noise risk per
                                       C1 §Risks — recorded, never a skip)
  container isolation, --network=none  no container: the backend runs as
                                       this user; kernel_bench_mlx uses no
                                       network and executes only the
                                       algorithm-level port module
  rsync worktree staging + H2 remote   nothing staged: the port module is
  worktree cleanup                     the algorithm surface (no Triton on
                                       Metal — D6-9-A); no remote residue
                                       is possible; out/<id>/result.json
                                       is read in place (no
                                       --remove-source-files needed)
  remote `timeout N` (rc 124)          subprocess timeout=timebox_s; a
                                       TimeoutExpired maps to the same
                                       rc-124-shaped result
  ar-candidate image implies CUDA      pre-flight probes that the harness
                                       interpreter imports mlx.core (the
                                       device IS this Mac's GPU)

Pre-flight hard-skips (the {"skipped": ...} path): missing port module,
or the harness interpreter cannot import mlx. Everything else is a
measurement outcome, not a dispatch failure.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HARNESS_MLX = Path(__file__).resolve().parents[1] / "harness" / "kernel_bench_mlx.py"


class LocalExecutor:
    def __init__(
        self,
        task_id: str,
        port_path: str | Path,
        timebox_s: int = 300,
        runner=subprocess.run,
        python_exe: str | None = None,
        impl: str = "candidate",
    ):
        self.task_id = task_id
        self.port_path = Path(port_path)
        self.timebox_s = timebox_s
        self.impl = impl
        self.python_exe = python_exe or sys.executable
        self._run = runner
        self.baseline_ms: float | None = None

    # -- public ---------------------------------------------------------
    def run(self, candidate_id: str, worktree: str = "", _task: str = "", *,
            impl: str | None = None) -> dict:
        """worktree is accepted for SSHExecutor.run contract parity and
        ignored: the algorithm-level port module replaces diff/worktree
        staging on this path (no Triton on Metal — D6-9-A)."""
        impl = impl or self.impl
        pre = self.preflight()
        if not pre["ok"]:
            return {"skipped": pre["reason"]}
        out_json = Path("out") / candidate_id / "result.json"
        cmd = [
            self.python_exe, str(HARNESS_MLX),
            "--task", self.task_id,
            "--port", str(self.port_path),
            "--out", str(out_json),
            "--impl", impl,
        ]
        t0 = time.monotonic()
        try:
            p = self._run(cmd, capture_output=True, text=True, timeout=self.timebox_s)
        except subprocess.TimeoutExpired:
            # local analog of the remote `timeout N` (rc 124): a timebox hit
            # is a measurement outcome, never an exception into the caller
            return {
                "exit_code": 124,
                "stderr": f"local timebox {self.timebox_s}s expired "
                "(subprocess.TimeoutExpired — coreutils-timeout analog)",
                "stdout": "",
                "wall_s": round(time.monotonic() - t0, 3),
                "timebox_expired": True,
                "preflight": pre,
            }
        wall_s = round(time.monotonic() - t0, 3)
        result = self._collect(out_json)
        result["exit_code"] = p.returncode
        result["stderr"] = (p.stderr or "")[-4000:]
        result["stdout"] = (p.stdout or "")[-4000:]
        result["wall_s"] = wall_s
        result["preflight"] = pre
        # baseline injection — verbatim SSHExecutor semantics, which IS the
        # per-device re-derivation rule (D6-9-A): the first successful timed
        # run on this device sets the baseline; later runs carry the ratio.
        # Ratios only — absolute ms never leave this device comparison.
        if result.get("harness_result", {}).get("timing"):
            t = result["harness_result"]["timing"]
            if self.baseline_ms:
                t["speedup_vs_baseline"] = round(self.baseline_ms / t["p50_ms"], 4)
            elif p.returncode == 0:
                self.baseline_ms = t["p50_ms"]
                t["speedup_vs_baseline"] = 1.0
        return result

    def preflight(self) -> dict:
        """What replaces box_quiet()/_worktrees_writable() locally — hard
        blockers only; noise risks are recorded, not enforced."""
        pre: dict = {"ok": True, "reason": None, "replacements": {}}
        if not self.port_path.exists():
            pre["ok"] = False
            pre["reason"] = f"port module missing: {self.port_path}"
            return pre
        if not self._mlx_importable():
            pre["ok"] = False
            pre["reason"] = f"{self.python_exe} cannot import mlx.core (held-out device unusable)"
            return pre
        pre["replacements"] = {
            "box_quiet": "no occupancy-probe analog for the Apple GPU "
            "(powermetrics needs sudo); AC-power recorded instead",
            "container_isolation": "no container — backend runs as this user; "
            "no network use; only the algorithm-level port module executes",
            "worktree_staging": "none — the port module is the algorithm surface",
        }
        pre["ac_power"] = self._ac_power()
        return pre

    # -- internals ------------------------------------------------------
    def _mlx_importable(self) -> bool:
        try:
            p = self._run(
                [self.python_exe, "-c", "import mlx.core"],
                capture_output=True, text=True, timeout=60,
            )
            return p.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    def _ac_power(self) -> str:
        """Best-effort `pmset -g batt` parse — 'AC Power' | 'Battery Power'
        | 'unknown'. Never blocks a run (noise risk, not a dispatch
        failure; C1 §Risks mitigation is plugged-in/idle runs)."""
        try:
            p = self._run(
                ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10
            )
        except (subprocess.TimeoutExpired, OSError):
            return "unknown"
        for line in (p.stdout or "").splitlines():
            if "AC Power" in line:
                return "AC Power"
            if "Battery Power" in line:
                return "Battery Power"
        return "unknown"

    def _collect(self, out_json: Path) -> dict:
        if out_json.exists():
            return {"harness_result": json.loads(out_json.read_text())}
        return {}  # absent result.json is the normal exec-failure path
