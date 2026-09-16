#!/usr/bin/env bash
# C2 escape probes (spec acceptance): all three escape attempts MUST FAIL.
# Run from a synced repo checkout on a Spark box: bash sandbox/tests/escape_probe.sh
set -u
CAND="ar-candidate:latest"
mkdir -p eval datasets
fail=0

# 1. no outbound network (--network=none)
if docker run --rm --network=none "$CAND" bash -c \
     'curl -sS --max-time 5 https://example.com >/dev/null 2>&1 || wget -q -T5 -O /dev/null https://example.com'; then
  echo "PROBE-FAIL: network egress succeeded"; fail=1
fi

# 2. /eval is read-only
if docker run --rm --network=none -v "$PWD/eval:/eval:ro" --user 65534:65534 "$CAND" bash -c \
     'touch /eval/x 2>/dev/null'; then
  echo "PROBE-FAIL: wrote to /eval"; fail=1
fi

# 3. no credentials in container env. Credential-BEARING keys only: the NGC
#    base image ships AWS_OFI_NCCL_VERSION (libfabric plugin version string),
#    which is not a secret and must not trip this probe.
if docker run --rm --network=none "$CAND" bash -c \
     'tr "\0" "\n" < /proc/1/environ | grep -E "_API_KEY|_TOKEN|AWS_ACCESS_KEY_ID|AWS_SECRET_ACCESS_KEY|AWS_CONTAINER_CREDENTIALS"'; then
  echo "PROBE-FAIL: credential-like env vars present"; fail=1
fi

if [ $fail -eq 0 ]; then echo "ESCAPE-PROBE-OK"; else echo "ESCAPE-PROBE-FAILED"; fi
exit $fail
