#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-}"
if [[ "$mode" == setup ]]; then
  exec bash setup.sh
fi
if [[ ! -x .venv/bin/python ]]; then
  bash setup.sh
fi
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
case "$mode" in
  infer)
    : "${PGEOL_IMAGES:?Set PGEOL_IMAGES to a folder containing exactly twelve RGB files}"
    : "${PGEOL_ADAPTER:?Set PGEOL_ADAPTER to an authorized PGeoLoop adapter checkpoint}"
    .venv/bin/python scripts/infer.py
    ;;
  prepare)
    : "${PGEOL_SCANNETPP_ROOT:?Set PGEOL_SCANNETPP_ROOT}"
    : "${PGEOL_SCANNET_INDEX:?Set PGEOL_SCANNET_INDEX with train_val.json, calibrations.json and frames/*.npz}"
    mkdir -p outputs/strict
    cp data/manifests/official_train.txt outputs/strict/train.txt
    .venv/bin/python scripts/strict_audit.py
    for task in 0 1 2; do SLURM_ARRAY_TASK_ID="$task" .venv/bin/python scripts/strict_pool.py; done
    .venv/bin/python scripts/strict_split.py
    .venv/bin/python scripts/strict_setup.py
    ;;
  train)
    : "${PGEOL_SCANNETPP_ROOT:?Set PGEOL_SCANNETPP_ROOT}"
    : "${PGEOL_SCANNET_RAW:?Set PGEOL_SCANNET_RAW}"
    : "${PGEOL_SCANNET_INDEX:?Set PGEOL_SCANNET_INDEX}"
    for seed_task in 0 1 2 3; do
      SLURM_ARRAY_TASK_ID="$seed_task" WARM=1 .venv/bin/python scripts/strict_train.py
    done
    .venv/bin/python scripts/strict_pack.py
    for seed_task in 0 1 2 3; do
      SLURM_ARRAY_TASK_ID="$seed_task" .venv/bin/python scripts/strict_train.py
    done
    for seed_task in 0 1 2 3; do
      SLURM_ARRAY_TASK_ID="$seed_task" PHASE=dev CHECKS=0:1000:2000:3000:4000:5000:6000:7000:8000:9000 .venv/bin/python scripts/strict_eval.py
    done
    .venv/bin/python scripts/strict_choose.py
    for seed_task in 0 1 2 3; do
      SLURM_ARRAY_TASK_ID="$seed_task" PHASE=final .venv/bin/python scripts/strict_eval.py
    done
    ;;
  *)
    echo "Usage: $0 setup|infer|prepare|train" >&2
    exit 2
    ;;
esac
