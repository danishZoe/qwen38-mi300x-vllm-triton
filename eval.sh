#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPO_DIR/env.sh"

EVALSCOPE_BIN="${EVALSCOPE_BIN:-evalscope}"
OUT_DIR="${EVAL_OUT_DIR:-$WORK_DIR/accuracy}"
mkdir -p "$OUT_DIR"

DATASETS="${*:-gpqa_diamond gsm8k}"
for ds in $DATASETS; do
  if [ "$ds" = "gpqa_diamond" ]; then
    HUB="modelscope"
    GEN='{"temperature": 0.0, "max_tokens": 4096, "stream": true, "timeout": 300, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
  else
    HUB="huggingface"
    GEN='{"temperature": 0.0, "max_tokens": 2048, "stream": true, "timeout": 300, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
  fi
  echo "[eval] Running $ds (hub=$HUB)..."
  "$EVALSCOPE_BIN" eval \
    --model "$MODEL_NAME" \
    --api-url "http://127.0.0.1:${VLLM_PORT}/v1" \
    --api-key EMPTY \
    --eval-type openai_api \
    --datasets "$ds" \
    --dataset-hub "$HUB" \
    --eval-batch-size 64 \
    --generation-config "$GEN" \
    --work-dir "$OUT_DIR/$ds" > "$OUT_DIR/${ds}.log" 2>&1
done
echo "[eval] Done. Results saved to $OUT_DIR"
