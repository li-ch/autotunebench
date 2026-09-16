#!/usr/bin/env bash
# Materialize ar-engine:<name> on a Spark box. Run inside ~/autoserv.
# Path A: official image via the box's configured registry mirrors, retagged.
# Path B (fallback): source build from the pinned submodule in the NGC base.
set -euo pipefail
ENG=${1:?usage: build_engine_image.sh vllm|sglang}

get() { grep -E "^  $1:" config/engines.yaml | head -1 | sed 's/.*: *//' | tr -d '"'; }

VER=$(get version); SRC=$(get source); IMG=$(get image); TAG=$(get local_tag)

if [ "$SRC" = "official-image" ]; then
  docker pull "$IMG"
  docker tag "$IMG" "$TAG"
else
  docker build --build-arg ENGINE="$ENG" --build-arg PIN="$VER" \
    -t "$TAG" -f "engines/Dockerfile.$ENG" engines/
fi

echo "image-id: $(docker inspect --format '{{.Id}}' "$TAG")"
