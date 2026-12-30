#!/usr/bin/env bash
set -Eeuo pipefail
export MODEL=gemma4_e4b
exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/gemma4_entry_zenith.sh" "$@"
