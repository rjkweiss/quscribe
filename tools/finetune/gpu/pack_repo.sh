#!/usr/bin/env bash
# Run on your Mac, from the quscribe repo root. Makes quscribe_gpu.tar.gz with
# the code and data the GPU machine needs, leaving out environments, models,
# old runs, caches and secrets (.env).
#   bash tools/finetune/gpu/pack_repo.sh
set -euo pipefail
OUT=${1:-quscribe_gpu.tar.gz}
export COPYFILE_DISABLE=1   # no macOS ._ metadata files in the archive
tar --exclude='./.venv' --exclude='./.git' --exclude='./models' \
    --exclude='./runs' --exclude='./results' --exclude='./data/finetune' \
    --exclude='./quscribe_output' --exclude='*.pyc' --exclude='__pycache__' \
    --exclude='./.env' --exclude='./.env.*' --exclude='*.tar.gz' \
    --exclude='./.pytest_cache' --exclude='./.ruff_cache' \
    -czf "$OUT" .
echo "Wrote $OUT ($(du -h "$OUT" | cut -f1))"
tar -tzf "$OUT" | grep -E '(^|/)\.env' && echo "WARNING: an .env file is inside" || true
