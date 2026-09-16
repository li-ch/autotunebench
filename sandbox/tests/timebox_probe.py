"""C2 timebox acceptance (spec): deadloop candidates must be killed within
timebox ±5 s and leave the device schedulable. Run ON a Spark box:

    python3 sandbox/tests/timebox_probe.py [timebox_s] [n]

The env blacklist is parsed from config/autoresearch.yaml (single source).
No yaml dependency: only the flat env_blacklist line is needed here.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sandbox.runner import run_candidate


def load_env_blacklist() -> list[str]:
    text = (ROOT / "config" / "autoresearch.yaml").read_text()
    m = re.search(r"env_blacklist:\s*\[(.*)\]", text)
    if not m:
        raise SystemExit("env_blacklist not found in config/autoresearch.yaml")
    return [item.strip().strip("\"'") for item in m.group(1).split(",")]


def main() -> int:
    timebox_s = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    wt = ROOT / "out" / "timebox-probe"
    wt.mkdir(parents=True, exist_ok=True)
    blacklist = load_env_blacklist()
    ok = True
    for i in range(n):
        r = run_candidate(
            worktree_path=str(wt),
            eval_entry=["python3", "-c", "while True: pass"],
            timebox_s=timebox_s,
            candidate_id=f"timebox-probe-{i}",
            eval_dir=str(ROOT / "eval"),
            datasets_dir=str(ROOT / "datasets"),
            env_blacklist=blacklist,
            lock_path=str(wt / "bench.lock"),
        )
        in_tol = abs(r["wall_s"] - timebox_s) <= 5 and r["exit_code"] == 124
        ok = ok and in_tol
        print(
            f"cand {i}: exit={r['exit_code']} wall_s={r['wall_s']} "
            f"{'OK' if in_tol else 'OUT-OF-TOLERANCE'}",
            flush=True,
        )
    print("TIMEBOX-PROBE-PASS" if ok else "TIMEBOX-PROBE-FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
