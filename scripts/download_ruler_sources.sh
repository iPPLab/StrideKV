#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
json_dir="$root/data/ruler/synthetic/json"

python -m nltk.downloader punkt
(
  cd "$json_dir"
  python download_paulgraham_essay.py
  bash download_qa_dataset.sh
)
