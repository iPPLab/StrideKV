#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
exec python -m data.ruler.generate --model gradient_llama3 "$@"
