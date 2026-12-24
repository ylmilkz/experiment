#!/usr/bin/env bash
# Source this file; no global shell or Conda configuration is changed.
DSR_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export DSR_RUNTIME_ROOT="$DSR_REPO_ROOT/artifacts/runtime/training_ready_20261019"
export TMPDIR="$DSR_RUNTIME_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$DSR_RUNTIME_ROOT/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export SCREENDIR="$DSR_RUNTIME_ROOT/screen"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p -- "$TMPDIR" "$HF_HUB_CACHE" "$TORCH_HOME" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" \
    "$DSR_RUNTIME_ROOT/logs" "$DSR_RUNTIME_ROOT/reports" "$SCREENDIR"
chmod 700 "$SCREENDIR"
