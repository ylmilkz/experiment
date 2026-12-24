#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime_env.sh"
cd -- "$DSR_REPO_ROOT"
exec /etc/anaconda3/envs/dsr/bin/python -B src/train.py "$@"
