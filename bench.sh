#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPO_DIR/env.sh"

OUT_DIR="${BENCH_OUT_DIR:-$WORK_DIR/bench_opt}"
mkdir -p "$OUT_DIR"

# Warmup 2 requests
for _ in 1 2; do
  curl -sf --noproxy '*' -X POST "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25?\"}],\"temperature\":0.0,\"max_tokens\":64,\"chat_template_kwargs\":{\"enable_thinking\":false}}" >/dev/null
done

bash "$REPO_DIR/scripts/run_bench_client.sh" 16384 512 1 4 "$OUT_DIR"
bash "$REPO_DIR/scripts/run_bench_client.sh" 16384 512 8 8 "$OUT_DIR"
bash "$REPO_DIR/scripts/run_bench_client.sh" 16384 512 32 32 "$OUT_DIR"
python3 "$REPO_DIR/scripts/parse_bench_summary.py" "$OUT_DIR"
