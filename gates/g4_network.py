"""G4: network-isolated evaluation (spec C6), asserted at `sandboxed`.

The container must expose ONLY the loopback interface (--network=none gives
no eth0). A gate that cannot verify its own precondition fails closed: a
missing/unreachable container is a G4 failure, not an n/a.
"""

from __future__ import annotations

import subprocess

from gates.schema import GateVerdict


def check_g4_network(container_id: str, _run=subprocess.run) -> GateVerdict:
    p = _run(
        ["docker", "exec", container_id, "ls", "/sys/class/net"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p.returncode != 0:
        return GateVerdict("fail", f"cannot inspect container network namespace: {p.stderr[:200]}")
    ifaces = [i for i in p.stdout.split() if i not in ("lo",)]
    if ifaces:
        return GateVerdict("fail", f"non-loopback interfaces present: {ifaces}")
    return GateVerdict("pass", "only loopback present in netns")
