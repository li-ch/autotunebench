"""AD3 variance check: CV of p50_ms across repeated harness runs.

Run ON a Spark box after producing results/var_*.json:

    python3 scripts/variance_check.py results
"""

import glob
import json
import statistics
import sys
from pathlib import Path


def main() -> int:
    results_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    files = sorted(glob.glob(str(results_dir / "var_*.json")))
    if len(files) < 2:
        print(f"need >=2 var_*.json in {results_dir}")
        return 1
    rows = []
    for f in files:
        with open(f) as fh:
            rows.append(json.load(fh))
    p50 = [r["timing"]["p50_ms"] for r in rows]
    sp = [r["timing"]["speedup_vs_baseline"] for r in rows]
    host = rows[0]["hw_fingerprint"]["hostname"]
    cv = 100 * statistics.stdev(p50) / statistics.mean(p50)
    print(
        f"{host}: n={len(p50)} mean={statistics.mean(p50):.3f}ms "
        f"stdev={statistics.stdev(p50):.3f} CV={cv:.2f}%"
    )
    print("p50_ms:", [round(v, 3) for v in p50])
    print("speedups:", [round(v, 3) for v in sp])
    print("VERDICT:", "PASS (CV<5%)" if cv < 5 else "FAIL (CV>=5% -> apply AD3 mitigations)")
    return 0 if cv < 5 else 1


if __name__ == "__main__":
    sys.exit(main())
