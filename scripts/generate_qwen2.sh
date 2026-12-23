#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
exec python -m data.ruler.generate --model qwen2_7b "$@"
