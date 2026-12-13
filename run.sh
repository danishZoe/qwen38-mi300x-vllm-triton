#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPO_DIR/env.sh"

if [ ! -d "$MODEL_PATH" ]; then
  echo "[error] MODEL_PATH does not exist: $MODEL_PATH" >&2
  echo "Please run: export MODEL_PATH=/your/local/path/to/Qwen3.8-27B-FP8" >&2
  exit 2
fi

mkdir -p "$WORK_DIR" "$CACHE_DIR/hf" "$CACHE_DIR/vllm" "$CACHE_DIR/aiter_jit"
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

HOOK_PYTHONPATH="$REPO_DIR/hook"
if [ "$VLLM_ATTN_3D_MTP_TRITON" = "0" ] && [ "$VLLM_GDN_MTP_TRITON_FUSE" = "0" ]; then
  HOOK_PYTHONPATH=""
fi

echo "[run] Starting $CONTAINER_NAME (ATTN_3D=$VLLM_ATTN_3D_MTP_TRITON, GDN_FUSE=$VLLM_GDN_MTP_TRITON_FUSE)..."
docker run -d --pull=never --network=host --ipc=host \
  --name "$CONTAINER_NAME" \
  --device=/dev/kfd --device=/dev/dri --group-add video --shm-size=64g \
  -e HIP_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HOME="$CACHE_DIR/hf" \
  -e VLLM_CACHE_ROOT="$CACHE_DIR/vllm" \
  -e AITER_JIT_DIR="$CACHE_DIR/aiter_jit" \
  -e JIT_WORKSPACE_DIR="$CACHE_DIR/aiter_jit" \
  -e VLLM_ROCM_USE_AITER=1 \
  -e HIP_FORCE_DEV_KERNARG=1 \
  -e TORCH_BLAS_PREFER_HIPBLASLT=1 \
  -e SAFETENSORS_FAST_GPU=1 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  -e VLLM_GDN_MTP_TRITON_FUSE="$VLLM_GDN_MTP_TRITON_FUSE" \
  -e VLLM_ATTN_3D_MTP_TRITON="$VLLM_ATTN_3D_MTP_TRITON" \
  ${HOOK_PYTHONPATH:+-e PYTHONPATH="$HOOK_PYTHONPATH"} \
  -v "$REPO_DIR:$REPO_DIR:ro" \
  -v "$MODEL_PATH:$MODEL_PATH:ro" \
  -v "$WORK_DIR:$WORK_DIR:rw" \
  "$VLLM_IMAGE" \
  "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --tensor-parallel-size 1 \
    --attention-backend TRITON_ATTN \
    --additional-config '{"gdn_prefill_backend":"aiter_flydsl"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --no-enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --trust-remote-code >/dev/null

for i in $(seq 1 240); do
  if curl -sf --noproxy '*' --max-time 3 "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null; then
    echo "[run] vLLM READY on 127.0.0.1:${VLLM_PORT} after $((i*2))s"
    docker logs "$CONTAINER_NAME" 2>&1 | grep "\[vllm_patch_hook\]" || true
    exit 0
  fi
  if ! docker ps -q -f "name=^/${CONTAINER_NAME}$" | grep -q .; then
    echo "[run] ERROR container exited early:" >&2
    docker logs --tail 60 "$CONTAINER_NAME" 2>&1 || true
    exit 1
  fi
  sleep 2
done
echo "[run] ERROR startup timeout" >&2
exit 7
