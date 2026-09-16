"""C1 MLX probe, step 1: environment snapshot (Mac-local, no Spark boxes).

Records the software/hardware fingerprint an MLX device backend would put
into the C3 result's `hw_fingerprint` field, plus interpreter/package
versions. Writes results/env.json.
"""

from __future__ import annotations

import json
import platform
import socket
import sys
from importlib import metadata
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "env.json"


def main() -> None:
    import mlx.core as mx

    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": socket.gethostname(),
    }
    for pkg in ("mlx", "mlx-metal", "mlx-lm", "torch", "numpy"):
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None

    info["mx.default_device"] = str(mx.default_device())
    info["mx.metal.is_available"] = bool(mx.metal.is_available())
    if mx.metal.is_available():
        di = mx.metal.device_info()
        # keep only JSON-serializable scalars
        info["metal_device_info"] = {
            k: (v if isinstance(v, (str, int, float, bool)) else str(v))
            for k, v in di.items()
        }
    info["torch_backends"] = {}
    try:
        import torch

        info["torch_backends"] = {
            "mps_available": torch.backends.mps.is_available(),
            "cuda_available": torch.cuda.is_available(),
        }
    except Exception as exc:  # noqa: BLE001
        info["torch_backends"] = {"error": str(exc)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(info, indent=1, sort_keys=True))
    print(json.dumps(info, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
