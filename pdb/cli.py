"""pdb CLI — the human trajectory-mining interface (spec §6).

python -m pdb.cli lineage --task spec_decode_pilot --show committed
python -m pdb.cli bottleneck-hist --task spec_decode_pilot
python -m pdb.cli hint-failures --min-fails 3
python -m pdb.cli divergence --hw-pair dgx-spark-1,dgx-spark-2
"""

from __future__ import annotations

import argparse
import json
import sys
from pdb import store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pdb")
    ap.add_argument("--db", default="pdb/variants.db")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("lineage")
    p.add_argument("--task", required=True)
    p.add_argument("--show", choices=["all", "committed"], default="all")

    p = sub.add_parser("bottleneck-hist")
    p.add_argument("--task", required=True)

    p = sub.add_parser("hint-failures")
    p.add_argument("--min-fails", type=int, default=3)

    p = sub.add_parser("divergence")
    p.add_argument("--hw-pair", required=True, help="hostA,hostB")

    args = ap.parse_args(argv)
    conn = store.connect(args.db)
    if args.cmd == "lineage":
        rows = store.lineage(conn, args.task, committed_only=args.show == "committed")
        for r in rows:
            print(
                f"{r['id'][:8]}  {r['status']:<10} {r['score_bin'] or '-':<7} "
                f"{r['semantic_delta'][:80]}"
            )
        print(f"({len(rows)} variants)")
    elif args.cmd == "bottleneck-hist":
        print(json.dumps(store.bottleneck_hist(conn, args.task), indent=1))
    elif args.cmd == "hint-failures":
        print(json.dumps(store.hint_failures(conn, args.min_fails), indent=1))
    elif args.cmd == "divergence":
        a, b = [h.strip() for h in args.hw_pair.split(",")]
        print(json.dumps(store.divergence(conn, a, b), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
