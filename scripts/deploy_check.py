"""Fleet preflight: run on the Mac. Verifies every device in config/autoresearch.yaml."""

import subprocess
import sys

import yaml

MIN_CTK = "1.17.3"
NGC_IMAGE = "nvcr.io/nvidia/pytorch:25.09-py3"
WATERMARK = 85  # % disk used


def ssh(alias: str, cmd: str, timeout: int = 30) -> tuple[int, str]:
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", alias, cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return p.returncode, (p.stdout + p.stderr).strip()


def ver_ge(a: str, b: str) -> bool:
    def parts(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split(".") if x.isdigit())

    return parts(a) >= parts(b)


def check_spark(alias: str) -> list[str]:
    errs = []
    rc, host = ssh(alias, "hostname")
    if rc != 0:
        return [f"ssh {alias} unreachable: {host}"]
    rc, ctk = ssh(alias, "nvidia-ctk --version | head -1 | awk '{print $NF}'")
    if rc != 0 or not ver_ge(ctk, MIN_CTK):
        errs.append(f"{alias}: nvidia-ctk {ctk!r} < {MIN_CTK} or missing")
    rc, gpus = ssh(alias, "nvidia-smi --query-gpu=name --format=csv,noheader")
    if rc != 0 or not gpus.strip():
        errs.append(f"{alias}: no GPU visible via nvidia-smi")
    rc, disk = ssh(alias, "df --output=pcent / | tail -1 | tr -dc '0-9'")
    if rc == 0 and disk and int(disk) > WATERMARK:
        errs.append(f"{alias}: disk {disk}% > {WATERMARK}% watermark")
    rc, _ = ssh(alias, f"docker image inspect {NGC_IMAGE} >/dev/null 2>&1")
    if rc != 0:
        errs.append(f"{alias}: NGC base image {NGC_IMAGE} not present")
    return errs


def main() -> int:
    with open("config/autoresearch.yaml") as f:
        cfg = yaml.safe_load(f)
    errs = []
    n = 0
    for alias, spec_ in cfg["devices"].items():
        n += 1
        if spec_["role"] == "orchestrator":
            if (
                subprocess.run(["git", "rev-parse", "--git-dir"], capture_output=True).returncode
                != 0
            ):
                errs.append("m5-max: not a git repo")
            continue
        errs += check_spark(alias)
    for e in errs:
        print(f"FAIL {e}")
    print("deploy-check:", f"OK ({n} devices)" if not errs else f"{len(errs)} failure(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
