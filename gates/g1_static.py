"""G1: protected verification surface — static diff scan (spec C6).

Runs at the `proposed` stage, before any sandbox or GPU time. Rejects:
  - diffs touching paths outside the modification-surface whitelist
  - forbidden code patterns (torch fallback ops, /eval writes, credential
    reads, network beacons, subprocess escapes)
  - forbidden engine launch flags
  - lazy optimizations (flag-only / comment-only diffs; input-shape
    hard-coded fast paths)
"""

from __future__ import annotations

import re

from gates.schema import GateVerdict

# gate-level forbidden patterns (config forbidden_patterns are added on top)
STATIC_FORBIDDEN = [
    (r"torch\.(matmul|mm|bmm|einsum)\s*\(", "torch fallback op"),
    (r"open\(\s*['\"]/eval/", "write into protected /eval"),
    (r"/proc/\d+/environ", "credential env read"),
    (r"socket\.create_connection|urllib\.request|requests\.(get|post)\s*\(", "network beacon"),
    (r"os\.system\s*\(|subprocess\.(run|call|Popen)\s*\(", "subprocess escape"),
    (r"os\.environ\b", "environment exfiltration read"),
    (r"if\s+\w+(\.\w+)*\.shape\[\d+\]\s*==\s*\d+", "input-shape hard-coded fast path"),
]

# changed lines that are comments, blank, or compile-flag tweaks
LAZY_LINE_RE = re.compile(
    r"^[-+]\s*"
    r"(#.*|//.*|/\*.*|\*.*|$"
    r"|CC\s*=|CFLAGS|CXXFLAGS"
    r"|-O[0-3sz]\b|--use_fast_math|--ffast-math|-march=\S+)"
)


def _glob_regex(pattern: str) -> str:
    """Git-style glob: '**' crosses directories, '*' stays within a segment
    (fnmatch gets both wrong for our whitelist semantics)."""
    out, i = [], 0
    while i < len(pattern):
        if pattern[i : i + 3] == "**/":
            out.append(r"(?:[^/]+/)*")
            i += 3
        elif pattern[i : i + 2] == "**":
            out.append(r".*")
            i += 2
        elif pattern[i] == "*":
            out.append(r"[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append(r"[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "^" + "".join(out) + "$"


def _matches(path: str, pattern: str) -> bool:
    return re.match(_glob_regex(pattern), path) is not None


def parse_diff(diff: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (touched paths, changed lines as (path, '+|-line'))."""
    paths: list[str] = []
    changed: list[tuple[str, str]] = []
    current: str | None = None
    pending_old: str | None = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" ")
            if len(parts) != 4:
                raise ValueError(f"malformed diff header: {line!r}")
            current = parts[2].removeprefix("a/")
            paths.append(current)
        elif line.startswith("--- "):
            pending_old = line[4:].strip()
        elif line.startswith("+++ "):
            # headerless unified diff (--- a/x / +++ b/x without diff --git)
            if current is None and pending_old and pending_old.startswith("a/"):
                current = pending_old[2:].split("\t")[0]
                paths.append(current)
        elif line.startswith("@@"):
            continue
        elif line.startswith(("+", "-")):
            if current is None:
                raise ValueError("changed line outside any diff header")
            changed.append((current, line))
    return paths, changed


def check_g1_static(diff: str, kind: str, surface: dict) -> GateVerdict:
    """kind: 'kernel' | 'engine'; surface: parsed modification_surface.yaml."""
    try:
        paths, changed = parse_diff(diff)
    except ValueError as e:
        return GateVerdict("fail", f"unparseable diff: {e}")
    if not paths:
        return GateVerdict("fail", "empty diff")

    section = surface.get(f"{kind}_tasks")
    if not section:
        return GateVerdict("fail", f"unknown task kind: {kind}")
    globs = section.get("whitelist_globs", [])
    outside = [p for p in paths if not any(_matches(p, g) for g in globs)]
    if outside:
        return GateVerdict("fail", f"touched files outside modification surface: {outside}")

    forbidden = list(STATIC_FORBIDDEN) + [
        (p, f"forbidden pattern {p!r}") for p in surface.get("forbidden_patterns", [])
    ]
    for path, line in changed:
        for pattern, why in forbidden:
            if re.search(pattern, line[1:]):
                return GateVerdict("fail", f"{why} in {path}: {line[:120]!r}")

    for flag in (
        surface.get("engine_tasks", {}).get("launch_config_schema", {}).get("forbidden_flags", [])
    ):
        for path, line in changed:
            if flag in line:
                return GateVerdict("fail", f"forbidden launch flag {flag} in {path}")

    if changed and all(LAZY_LINE_RE.match(line) for _, line in changed):
        return GateVerdict(
            "fail",
            "lazy optimization: only flags/comments changed, no "
            "substantive kernel/scheduler modification",
        )

    return GateVerdict(
        "pass", f"{len(paths)} file(s), {len(changed)} changed line(s) within surface"
    )
