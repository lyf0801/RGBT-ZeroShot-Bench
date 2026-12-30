#!/usr/bin/env bash
set -Eeuo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$DIR/qwen_rec_common.sh" --family qwen2vl --size 7b --modality RGB "$@"
