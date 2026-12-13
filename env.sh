#!/usr/bin/env bash
# Unified environment source for Qwen3.8-27B-FP8 on MI300X (vLLM ROCm).

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-/path/to/Qwen3.8-27B-FP8}"
export MODEL_NAME="${MODEL_NAME:-Qwen3.8-27B-FP8}"
export VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai-rocm:v0.32.0}"
export WORK_DIR="${WORK_DIR:-$REPO_DIR/outputs}"
export CACHE_DIR="${CACHE_DIR:-$WORK_DIR/cache}"

export VLLM_PORT="${VLLM_PORT:-18210}"
export CONTAINER_NAME="${CONTAINER_NAME:-qwen38_mi300x_vllm_triton}"

# Pure-Triton MTP=3 hook switches (1=enabled, 0=disabled)
export VLLM_ATTN_3D_MTP_TRITON="${VLLM_ATTN_3D_MTP_TRITON:-1}"
export VLLM_GDN_MTP_TRITON_FUSE="${VLLM_GDN_MTP_TRITON_FUSE:-1}"

# ROCm runtime defaults
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
