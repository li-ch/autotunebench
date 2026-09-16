"""C2EngineExecutor: dispatch a candidate to a Spark box over SSH.

The candidate worktree is created on the Mac (G1 + apply_diff ran there),
rsynced to the box, and evaluated inside a network-less container:

- kind="engine": ar-engine image, loopback engine + flush protocol +
  paired seeds (harness/engine_bench.py); speedup_vs_baseline is injected
  against a base-config measurement taken at session start.
- kind="kernel": ar-candidate image, correctness + do_bench
  (harness/kernel_bench.py).

The result JSON is rsynced back with --remove-source-files (spec §3.2).
profile() re-runs a kept candidate under NCU (D3c: ratchet-keeps only),
re-staging the remote worktree itself before the mount (P5, fix (b)), and
returns the raw CSV text for the ASI pipeline.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from orchestrator.docker import shell_flag_core

KERNEL_IMAGE = "ar-candidate:latest"


class SSHExecutor:
    def __init__(
        self,
        box: str,
        task_id: str,
        timebox_s: int = 1800,
        engine_image: str = "ar-engine:vllm",
        hf_cache: str = "~/.cache/huggingface",
        runner=subprocess.run,
        kind: str = "engine",
    ):
        self.box = box
        self.task_id = task_id
        self.timebox_s = timebox_s
        self.image = KERNEL_IMAGE if kind == "kernel" else engine_image
        self.kind = kind
        self.hf_cache = hf_cache
        self._run = runner
        self.baseline_ms: float | None = None

    # -- public ---------------------------------------------------------
    def run(self, candidate_id: str, worktree: str, _task: str = "") -> dict:
        quiet = self.box_quiet()
        if quiet is None:
            # probe unreachable (W1, B4 deviation 1): an ssh outage must
            # pause the loop as skip+refund, not kill it with an exception
            return {"skipped": f"{self.box} unreachable (ssh timeout/error)"}
        if not quiet:
            return {"skipped": f"{self.box} busy (foreign GPU/container load)"}
        if not self._worktrees_writable():
            raise RuntimeError(
                f"{self.box}:~/autoserv/worktrees not writable — docker "
                "root-owned residue? Fix: chown via a container, see "
                "plans/away-2026-09-11-weekend/state/blocked.md (2026-09-11)"
            )
        remote_wt = f"autoserv/worktrees/{candidate_id}"
        self._rsync(f"{worktree}/", f"{self.box}:{remote_wt}/")
        cmd = build_run_command(
            self.box,
            remote_wt,
            self.task_id,
            self.timebox_s,
            self.image,
            harness="kernel_bench.py" if self.kind == "kernel" else "engine_bench.py",
        )
        t0 = time.monotonic()
        p = self._run(
            ["ssh", self.box, cmd], capture_output=True, text=True, timeout=self.timebox_s + 300
        )
        wall_s = round(time.monotonic() - t0, 3)
        result = self._collect(candidate_id, remote_wt)
        self._rm_remote_wt(candidate_id)  # H2: never leave remote worktrees
        result["exit_code"] = p.returncode
        result["stderr"] = (p.stderr or "")[-4000:]
        result["stdout"] = (p.stdout or "")[-4000:]
        result["wall_s"] = wall_s
        # persist stderr on the box for postmortem (out/ is gitignored noise)
        if p.returncode != 0:
            heredoc = (
                f"mkdir -p ~/autoserv/results && "
                f"cat > ~/autoserv/results/{candidate_id}.err <<'AREOF'\n"
                f"{(p.stderr or '')[-8000:]}\nAREOF"
            )
            self._run(["ssh", self.box, heredoc], capture_output=True, text=True)
        if result.get("harness_result", {}).get("timing"):
            t = result["harness_result"]["timing"]
            if self.baseline_ms:
                t["speedup_vs_baseline"] = round(self.baseline_ms / t["p50_ms"], 4)
            elif p.returncode == 0:
                self.baseline_ms = t["p50_ms"]
                t["speedup_vs_baseline"] = 1.0
        return result

    def profile(self, candidate_id: str, worktree: str, timeout_s: int = 600) -> str | None:
        """NCU-profile a kept candidate (D3c) and return the raw CSV text.

        Re-stages the remote worktree from the Mac-side `worktree` before
        the NCU mount (P5, owner decision 2026-09-14, fix (b)): run()'s H2
        tail already deleted it, and without a re-stage docker auto-creates
        an empty root-owned dir so profile_candidate.py is missing and NCU
        exits 2 (the `c28a618` regression; P1_report.md). The Mac-side
        worktree still exists here — step()'s finally cleanup runs only
        after profile() returns. Runs ONLY the candidate
        (scripts/profile_candidate.py), so the dominant kernel in the CSV
        is the candidate's. Caps per protocol-notes: SYS_ADMIN +
        seccomp=unconfined are load-bearing on GB10; no dram__* counters
        exist (LTS/L2 is the memory signal). No box_quiet() gate here
        (D2, owner decision 2026-09-15): occupancy is proven at run()
        entry and the only GPU load in between is our own just-finished
        bench — the post-bench sampling race silently degraded keeps to
        no-ASI (P6, BLOCKED.md + addendum). Failure returns None — the
        loop records the iteration without ASI (spec degraded mode), never
        fails the candidate for a profiling fault — and every degradation
        to None prints its reason (re-stage rsync / NCU exit code / no
        CSV parsed): P6's silent-None observability gap.
        """
        remote_wt = f"autoserv/worktrees/{candidate_id}"
        try:
            self._rsync(f"{worktree}/", f"{self.box}:{remote_wt}/")  # re-stage (fix b)
        except RuntimeError as exc:
            self._rm_remote_wt(candidate_id)  # H2: a failed re-stage leaves no residue
            print(
                f"[{candidate_id}] profile degraded to None: re-stage rsync failed: {exc}",
                flush=True,
            )
            return None
        cmd = (
            f"cd ~/autoserv && timeout {timeout_s} docker run --rm "
            f"--network=none --gpus all "
            f"--cap-add=SYS_ADMIN --security-opt seccomp=unconfined "
            f'--entrypoint "" --user 0:0 -e HF_HUB_OFFLINE=1 '
            f"-v $HOME/{remote_wt}:/workspace:rw {self.image} "
            f"ncu --set detailed --target-processes all --csv --page raw "
            f"python3 /workspace/scripts/profile_candidate.py --task {self.task_id}"
        )
        p = self._run(
            ["ssh", self.box, cmd], capture_output=True, text=True, timeout=timeout_s + 120
        )
        csv = p.stdout if (p.returncode == 0 and p.stdout and '"Kernel Name"' in p.stdout) else None
        self._rm_remote_wt(candidate_id)  # H2: never leave remote worktrees
        if csv is None:
            reason = (
                f"NCU exited rc={p.returncode}: {(p.stderr or '')[-300:]}"
                if p.returncode != 0
                else "no NCU CSV parsed from stdout"
            )
            print(f"[{candidate_id}] profile degraded to None: {reason}", flush=True)
        return csv

    def _rm_remote_wt(self, candidate_id: str) -> None:
        """Delete the remote worktree (H2, 2026-09-14: the pilot left 100
        dirs / ~14 GB because only Mac-side worktrees were cleaned).
        User-level delete first; if root-owned docker residue survives, a
        root container finishes the job. Best-effort and non-fatal — the
        B1 writability pre-flight catches accumulated damage either way."""
        rel = f"autoserv/worktrees/{candidate_id}"
        script = (
            f"find ~/{rel} -mindepth 1 -delete 2>/dev/null; rmdir ~/{rel} 2>/dev/null; "
            f"[ -d ~/{rel} ] || exit 0; "
            f"docker run --rm --user 0:0 --entrypoint '' -v $HOME/autoserv/worktrees:/w "
            f"{self.image} sh -c "
            f"'chown -R $(id -u):$(id -g) /w/{candidate_id} 2>/dev/null || "
            f"chown -R 1000:1000 /w/{candidate_id}; "
            f"find /w/{candidate_id} -mindepth 1 -delete; rmdir /w/{candidate_id}'"
        )
        try:
            self._run(
                ["ssh", "-o", "BatchMode=yes", self.box, script],
                capture_output=True,
                text=True,
                timeout=300,
            )
        except Exception as exc:  # noqa: BLE001 - cleanup must never fail a run
            print(f"remote worktree cleanup failed for {candidate_id}: {exc!r}", flush=True)

    def box_quiet(self) -> bool | None:
        """Occupancy pre-flight (protocol-notes §3): foreign GPU load or a
        non-ar container means the box is not ours to claim.

        Tri-state: True = quiet, False = provably not quiet (nonzero
        returncode or unparseable probe output — fail closed), None =
        unknown (the probe itself could not run: ssh TimeoutExpired or
        OSError). run() maps None to a skip+refund so a Mac<->box outage
        pauses the loop instead of raising into it (W1, B4 deviation 1:
        the 5/12 kill during scope d63e1a97)."""
        try:
            p = self._run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    self.box,
                    (
                        "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; "
                        "docker ps -q | wc -l"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return None
        except OSError:
            return None
        if p.returncode != 0:
            return False
        lines = [l.strip() for l in p.stdout.splitlines() if l.strip()]
        try:
            util = int(lines[0])
            containers = int(lines[1])
        except (ValueError, IndexError):
            return False
        return util < 10 and containers == 0

    # -- internals ------------------------------------------------------
    def _collect(self, candidate_id: str, remote_wt: str) -> dict:
        out_local = Path(f"out/{candidate_id}")
        out_local.mkdir(parents=True, exist_ok=True)
        try:
            self._rsync(
                f"{self.box}:{remote_wt}/out/result.json",
                f"{out_local}/result.json",
                remove_source=True,
            )
        except RuntimeError:
            pass  # absent result.json is the normal exec-failure path
        f = out_local / "result.json"
        if f.exists():
            return {"harness_result": json.loads(f.read_text())}
        return {}

    def _worktrees_writable(self) -> bool:
        """A root-owned ~/autoserv/worktrees (docker auto-create residue)
        makes every rsync fail silently — pre-flight it (2026-09-12 incident:
        202 junk iterations before anyone noticed)."""
        p = self._run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                self.box,
                "mkdir -p ~/autoserv/worktrees && test -w ~/autoserv/worktrees",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return p.returncode == 0

    def _rsync(self, src: str, dst: str, remove_source: bool = False) -> None:
        args = ["rsync", "-a"] + (["--remove-source-files"] if remove_source else []) + [src, dst]
        p = self._run(args, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(
                f"rsync {src} -> {dst} failed (rc={p.returncode}): {(p.stderr or '')[-500:]}"
            )


def build_run_command(
    box: str,
    remote_wt: str,
    task_id: str,
    timebox_s: int,
    image: str,
    harness: str = "engine_bench.py",
) -> str:
    """Exposed for tests: the exact remote command an execution produces.
    The container flag core is shared with sandbox/runner.py (D9) via
    orchestrator.docker so the two dispatch paths cannot drift apart."""
    return (
        f"cd ~/autoserv && mkdir -p results ~/.cache/vllm && "
        f"timeout {timebox_s} docker run --rm {shell_flag_core()} "
        f"-v $HOME/{remote_wt}:/workspace:rw "
        f"-v $HOME/autoserv/eval:/eval:ro "
        f"-v $HOME/.cache/vllm:/root/.cache/vllm:rw "
        f"-v ~/.cache/huggingface:/root/.cache/huggingface:ro "
        f"{image} python3 /workspace/harness/{harness} "
        f"--task {task_id} --out /workspace/out/result.json; "
        f"exit $?"
    )
