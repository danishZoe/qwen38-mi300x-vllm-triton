#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_DIR/env.sh"

ISL="${1:?input len required}"
OSL="${2:?output len required}"
CONC="${3:?concurrency required}"
NP="${4:?num prompts required}"
OUT_DIR="${5:-$WORK_DIR/bench}"
mkdir -p "$OUT_DIR"

RES_FILE="bench_${ISL}_${OSL}_c${CONC}.json"
LOG_FILE="$OUT_DIR/bench_${ISL}_${OSL}_c${CONC}.log"

echo "[bench] Running ${ISL}/${OSL} C=${CONC} N=${NP} -> $OUT_DIR/$RES_FILE"
docker run --rm --pull=never --network=host \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HOME="$CACHE_DIR/hf" \
  -v "$MODEL_PATH:$MODEL_PATH:ro" \
  -v "$OUT_DIR:$OUT_DIR:rw" \
  --entrypoint "" \
  "$VLLM_IMAGE" \
  vllm bench serve \
    --backend openai-chat \
    --base-url "http://127.0.0.1:${VLLM_PORT}" \
    --endpoint /v1/chat/completions \
    --model "$MODEL_NAME" \
    --tokenizer "$MODEL_PATH" \
    --dataset-name random \
    --random-input-len "$ISL" \
    --random-output-len "$OSL" \
    --random-range-ratio 0.0 \
    --ignore-eos \
    --temperature 0 \
    --request-rate inf \
    --max-concurrency "$CONC" \
    --num-prompts "$NP" \
    --seed 1 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --save-result \
    --result-dir "$OUT_DIR" \
    --result-filename "$RES_FILE" > "$LOG_FILE" 2>&1
