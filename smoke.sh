#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPO_DIR/env.sh"

echo "[1/2] Running AMD ROCm/aiter + vLLM strict kernel acceptance tests..."
docker run --rm --pull=never --network=host --ipc=host \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --entrypoint python3 \
  -v "$REPO_DIR:$REPO_DIR:ro" \
  "$VLLM_IMAGE" \
  "$REPO_DIR/tests/verify_amd_accept.py"

if curl -sf --noproxy '*' --max-time 3 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null; then
  echo "[2/2] Running live HTTP completion smoke against 127.0.0.1:${VLLM_PORT}..."
  curl -sf --noproxy '*' -X POST "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25?\"}],\"temperature\":0.0,\"max_tokens\":64,\"chat_template_kwargs\":{\"enable_thinking\":false}}" | head -c 400
  echo ""
else
  echo "[2/2] Skipping live HTTP smoke (service not running; start with bash run.sh first)."
fi
