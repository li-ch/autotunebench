"""Audit log: append-only, daily-rotated, sha256 chain (spec §8).

Every gate rejection, quarantine adjudication, rebase, and budget stop is
recorded here; each line's hash covers the previous line's hash.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

GENESIS = "0" * 64


def _chain_file(base: Path) -> Path:
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    return base.parent / f"{base.stem}-{day}.log"


def append_audit(audit_path: str | Path, event: str, detail: dict) -> str:
    base = Path(audit_path)
    path = _chain_file(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = GENESIS
    if path.exists() and path.stat().st_size:
        prev = path.read_text().splitlines()[-1].split("\t", 1)[0]
    ts = datetime.now(UTC).isoformat()
    body = json.dumps({"ts": ts, "event": event, "detail": detail}, sort_keys=True, default=str)
    h = hashlib.sha256((prev + body).encode()).hexdigest()
    with path.open("a") as f:
        f.write(f"{h}\t{body}\n")
    return h


def verify_chain(audit_path: str | Path) -> bool:
    base = Path(audit_path)
    path = _chain_file(base)
    if not path.exists():
        return True
    prev = GENESIS
    for line in path.read_text().splitlines():
        h, body = line.split("\t", 1)
        if hashlib.sha256((prev + body).encode()).hexdigest() != h:
            return False
        prev = h
    return True
