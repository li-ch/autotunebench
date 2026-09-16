"""Salvage missing import lines in generated candidates (one-off, 2026-09-14).

deepseek-flash sometimes emits the imports OUTSIDE the fence; the extracted
file then starts at `class Model` and NameErrors at import. Prepend the
standard preamble for exactly the symbols the code uses — semantics
untouched, no LLM calls.
"""

from __future__ import annotations

import re
from pathlib import Path

CANDS = Path(__file__).resolve().parents[1] / "experiments/kernelbench_l1/candidates"

RULES = [
    (r"\btorch\.", "import torch"),
    (r"\bnn\.", "import torch.nn as nn"),
    (r"\bF\.", "import torch.nn.functional as F"),
    (r"\bmath\.", "import math"),
    (r"^import triton$|\btriton\.", "import triton"),
    (r"\btl\.", "import triton.language as tl"),
]


def salvage(code: str) -> tuple[str, list[str]]:
    have = set(re.findall(r"^\s*(?:import|from)\s+([\w.]+)", code, re.MULTILINE))
    added = []
    for pattern, stmt in RULES:
        module = stmt.split()[-1].split(" as ")[0]
        if re.search(pattern, code, re.MULTILINE) and not any(
            h == module or h.startswith(module + ".") for h in have
        ):
            added.append(stmt)
    if not added:
        return code, []
    # insert after any existing imports; else at the very top
    lines = code.splitlines(keepends=True)
    last_import = max(
        (i for i, l in enumerate(lines) if re.match(r"\s*(?:import|from)\s", l)), default=-1
    )
    for j, stmt in enumerate(added):
        lines.insert(last_import + 1 + j, stmt + "\n")
    return "".join(lines), added


def main() -> None:
    fixed = 0
    for f in sorted(CANDS.glob("*.py")):
        code = f.read_text()
        if re.search(r"^\s*(?:import|from)\s", code, re.MULTILINE):
            continue  # already imports something — only the bare ones crash
        new, added = salvage(code)
        if added:
            f.write_text(new)
            fixed += 1
            print(f"{f.stem}: +{added}")
    print(f"salvaged {fixed} files")


if __name__ == "__main__":
    main()
