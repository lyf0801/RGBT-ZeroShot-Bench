#!/usr/bin/env bash
# Thermal evaluation with the FP32 configuration.
set -Eeuo pipefail
LAUNCHER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$LAUNCHER_DIR/ape_t.sh" "$@"
