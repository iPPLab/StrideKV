#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

apply_once() {
  local repo="$1"
  local patch="$2"
  if git -C "$repo" apply --reverse --check "$patch" >/dev/null 2>&1; then
    echo "already applied: $(basename "$patch")"
    return 0
  fi
  git -C "$repo" apply "$patch"
  echo "applied: $(basename "$patch")"
}

apply_once "$ROOT/third_party/flashinfer" "$ROOT/patches/flashinfer-gqa-5-7.patch"
apply_once "$ROOT/third_party/raft" "$ROOT/patches/raft-bfloat16-vectorized.patch"
apply_once "$ROOT/third_party/raft" "$ROOT/patches/raft-rapids-pinned.patch"
