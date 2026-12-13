#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPO_DIR/env.sh"

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
echo "[stop] Stopped $CONTAINER_NAME"
