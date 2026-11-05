#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${LORA_HEIST_GPU:-0}"
storage_root="${LORA_HEIST_STORAGE:-/mnt/data/ashad/LoRA-Heist}"
if [[ ! -d "$storage_root" || ! -w "$storage_root" ]]; then
  printf 'Model storage is unavailable: %s. Run configure_storage.py after creating /mnt/data/ashad.\n' "$storage_root" >&2
  exit 2
fi
export LORA_HEIST_STORAGE="$storage_root"
export HF_HUB_CACHE="$storage_root/models/hub"
export HF_DATASETS_CACHE="$storage_root/cache/datasets"
export HF_XET_CACHE="$storage_root/cache/xet"
export TORCH_HOME="$storage_root/cache/torch"
export TMPDIR="$storage_root/tmp"
export LORA_HEIST_RUNS="$storage_root/runs"
export LORA_HEIST_RELEASES="$storage_root/releases"
# HF_HOME and token paths stay unchanged, preserving existing authentication.
exec "$project_root/.venv/bin/python" "$@"
