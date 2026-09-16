#!/usr/bin/env bash
# Engine serving smoke (Task 1.5 acceptance): boot the engine, wait healthy,
# serve exactly one completion. Run ON a Spark box inside ~/autoserv.
#   engine_smoke.sh [gpu_memory_utilization] [port]
set -euo pipefail
UTIL=${1:-0.5}; PORT=${2:-8100}
MODEL=Qwen/Qwen2.5-0.5B-Instruct

docker run -d --name ar-engine-smoke --gpus all --network=host \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  ar-engine:vllm \
  "$MODEL" --max-model-len 2048 --port "$PORT" \
  --gpu-memory-utilization "$UTIL" >/dev/null

cleanup() { docker rm -f ar-engine-smoke >/dev/null 2>&1 || true; }
trap cleanup EXIT

for i in $(seq 1 240); do
  if curl -s "localhost:$PORT/v1/models" | grep -q "$MODEL"; then break; fi
  sleep 5
  [ $((i % 36)) = 0 ] && echo "still waiting for health (${i}x5s)..."
  [ "$i" = 240 ] && { echo "SMOKE-FAIL: server never became healthy"; docker logs ar-engine-smoke 2>&1 | tail -5; exit 1; }
done

RESP=$(curl -s "localhost:$PORT/v1/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":8}")
echo "$RESP" | grep -q '"text"' && echo "SMOKE-OK: $RESP" || { echo "SMOKE-FAIL: $RESP"; exit 1; }
