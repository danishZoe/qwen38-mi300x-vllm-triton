#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$REPO_DIR/stop.sh"
VLLM_ATTN_3D_MTP_TRITON=0 VLLM_GDN_MTP_TRITON_FUSE=0 bash "$REPO_DIR/run.sh"
BENCH_OUT_DIR="${WORK_DIR:-$REPO_DIR/outputs}/bench_baseline" bash "$REPO_DIR/bench.sh"
