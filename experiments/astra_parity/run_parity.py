#!/usr/bin/env python3
"""Mac-side driver for the Astra parity harness (P4, stages 2-3).

Stage 2 (CPU, always available):
    python3 run_parity.py validate    # structure-check every task dir
    python3 run_parity.py plan        # print the exact stage-3 dispatch
                                       # commands without running them

Stage 3 (GPU, ORCHESTRATOR-GATED per program P4's continuation ladder —
"Stage 2 -> 3 iff stage 2 committed AND GPU class free"):
    python3 run_parity.py dispatch --confirm-gpu-stage

Dispatch stages experiments/astra_parity/ to dgx-spark-1 over SSH (never
spark-2 — AD6), runs bench_task.py inside the pinned ar-engine:sglang
image (digest from config/engines.yaml) with the same container flag core
as every other candidate run (orchestrator/docker.py, D9 single source),
and saves captured JSONL records under results/<timestamp>/ (gitignored,
like all bench evidence).

No GPU work ever happens on the Mac; this driver only authors, checks,
and (when gated open) dispatches.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

TASKS = ("merge_state", "fused_add_rmsnorm", "silu_and_mul")
KNOWN_DTYPES = {"fp32", "fp16", "bf16"}
REQUIRED_TASK_KEYS = (
    "entry",
    "reference_entry",
    "kernel_paper_name",
    "kernel_sgl_name",
    "kind",
    "shapes",
    "dtypes",
    "atol",
    "rtol",
    "timing",
    "astra_reported",
    "modification_surface",
)


def _shell_flag_core() -> str:
    """Import the shared container flag core (D9) instead of restating it."""
    sys.path.insert(0, str(REPO_ROOT))
    from orchestrator.docker import shell_flag_core

    return shell_flag_core()


def _engine_image() -> str:
    engines = yaml.safe_load((REPO_ROOT / "config" / "engines.yaml").read_text())
    sg = engines["sglang"]
    return f"{sg['local_tag']}@{sg['digest']}"


def validate() -> int:
    failures = []
    for task_name in TASKS:
        tdir = HERE / task_name
        if not tdir.is_dir():
            failures.append(f"{task_name}: directory missing")
            continue
        files = {p.name for p in tdir.iterdir()}
        for needed in ("task.yaml", "reference.py", "candidate.py", "candidate.cu"):
            if needed not in files:
                failures.append(f"{task_name}: {needed} missing")
        spec_path = tdir / "task.yaml"
        if "task.yaml" not in files:
            continue
        try:
            spec = yaml.safe_load(spec_path.read_text())
        except yaml.YAMLError as exc:
            failures.append(f"{task_name}: task.yaml does not parse: {exc}")
            continue
        missing = [k for k in REQUIRED_TASK_KEYS if k not in spec]
        if missing:
            failures.append(f"{task_name}: task.yaml missing keys {missing}")
            continue
        if not spec["shapes"] or not all(isinstance(s, list) for s in spec["shapes"]):
            failures.append(f"{task_name}: shapes must be a non-empty list of lists")
        unknown = set(spec["dtypes"]) - KNOWN_DTYPES
        if unknown:
            failures.append(f"{task_name}: unknown dtypes {sorted(unknown)}")
        rep = spec["astra_reported"]
        if not rep.get("table2_speedup", 0) > 1.0:
            failures.append(f"{task_name}: astra_reported.table2_speedup must be > 1")
        for p in rep.get("per_shape", []):
            if tuple(p["shape"]) not in {tuple(s) for s in spec["shapes"]}:
                failures.append(f"{task_name}: reported per-shape {p['shape']} not in shapes")
        if spec["timing"].get("method") != "cuda_events":
            failures.append(f"{task_name}: timing.method must be cuda_events")
        globs = spec["modification_surface"].get("whitelist_globs", [])
        if not any(g.startswith(f"experiments/astra_parity/{task_name}/") for g in globs):
            failures.append(f"{task_name}: whitelist must cover this task dir")
    if not (HERE / "bench_task.py").is_file():
        failures.append("bench_task.py missing")
    if failures:
        for f in failures:
            print(f"FAIL {f}")
        return 1
    print(f"OK: {len(TASKS)} astra_parity tasks validate")
    return 0


def _dispatch_commands(host: str):
    image = _engine_image()
    flags = _shell_flag_core()
    remote_stage = "$HOME/autoserv/astra_parity_stage"  # expanded by the remote shell
    for task_name in TASKS:
        # Remote-relative destination (no leading /, no $HOME) so the path
        # resolves against the box's home, not the Mac's.
        rsync = f"rsync -az --delete {HERE}/ {host}:autoserv/astra_parity_stage/"
        docker = (
            f"ssh {host} 'cd ~/autoserv && timeout 1200 docker run --rm {flags} "
            f"-v {remote_stage}:/parity:ro {image} "
            f"python3 /parity/bench_task.py --task-dir /parity/{task_name}'"
        )
        yield task_name, rsync, docker


def plan(host: str) -> int:
    print(f"engine image: {_engine_image()}")
    for task_name, rsync, docker in _dispatch_commands(host):
        print(f"\n# {task_name}\n{rsync}\n{docker}")
    print(
        "\nNOTE: stage 3 is orchestrator-gated (GPU class must be free on "
        "spark-1); dispatch refuses to run without --confirm-gpu-stage."
    )
    return 0


def dispatch(host: str, confirm: bool) -> int:
    if "spark-2" in host:
        sys.exit("REFUSED: spark-2 is reserved (AD6); GPU work goes to spark-1 only")
    if not confirm:
        sys.exit(
            "REFUSED: stage 3 (GPU measurement) is orchestrator-gated. The "
            "orchestrator dispatches only when the GPU class on spark-1 is "
            "free of P1/P2 work. Pass --confirm-gpu-stage at dispatch time."
        )
    ts = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = HERE / "results" / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    for task_name, rsync, docker in _dispatch_commands(host):
        print(f"[{task_name}] staging ...", flush=True)
        subprocess.run(rsync, shell=True, check=True)
        print(f"[{task_name}] bench in container ...", flush=True)
        proc = subprocess.run(docker, shell=True, capture_output=True, text=True)
        (out_dir / f"{task_name}.jsonl").write_text(proc.stdout)
        (out_dir / f"{task_name}.stderr.txt").write_text(proc.stderr)
        print(proc.stdout)
        if proc.returncode != 0:
            print(f"[{task_name}] FAILED rc={proc.returncode}; stderr tail:")
            print(proc.stderr[-2000:])
            return proc.returncode
    print(f"records saved under {out_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--host", default="dgx-spark-1")
    p_disp = sub.add_parser("dispatch")
    p_disp.add_argument("--host", default="dgx-spark-1")
    p_disp.add_argument("--confirm-gpu-stage", action="store_true")
    args = ap.parse_args()
    if args.cmd == "validate":
        return validate()
    if args.cmd == "plan":
        return plan(args.host)
    return dispatch(args.host, args.confirm_gpu_stage)


if __name__ == "__main__":
    raise SystemExit(main())
