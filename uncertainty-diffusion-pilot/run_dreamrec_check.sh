#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${PYTHON:=python}"
: "${DREAMREC_ROOT:=/home/DreamRec}"
: "${CHECKPOINT_ROOT:=$DREAMREC_ROOT/runs/comparison-20261204}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
mkdir -p logs runs

if (($# == 0)); then
  set -- zhihu:17 zhihu:29 zhihu:53 yc:17 yc:29 yc:53
fi
for job in "$@"; do
  if [[ ! "$job" =~ ^(zhihu|yc):([0-9]+)$ ]]; then
    printf 'Expected dataset:seed, received %s\n' "$job" >&2
    exit 2
  fi
  dataset="${BASH_REMATCH[1]}"
  seed="${BASH_REMATCH[2]}"
  label="dreamrec-$dataset-$seed"
  if [[ -e "runs/$label" || -e "logs/$label.log" ]]; then
    printf 'Existing run %s. Preserve its evidence or choose another seed.\n' "$label" >&2
    exit 2
  fi
  printf '%s START %s\n' "$(date --iso-8601=seconds)" "$label"
  status=0
  timeout "${RUN_TIMEOUT:-1800}" "$PYTHON" -u check_dreamrec.py --dreamrec "$DREAMREC_ROOT" \
    --checkpoint "$CHECKPOINT_ROOT/fast-$dataset/baseline.pt" \
    --pilot-run "runs/$dataset-$seed" --dataset "$dataset" --seed "$seed" --output "runs/$label" \
    > "logs/$label.log" 2>&1 || status=$?
  printf '%s\n' "$status" > "logs/$label.exit"
  printf '%s END %s %s\n' "$(date --iso-8601=seconds)" "$label" "$status"
  if ((status != 0)); then
    exit "$status"
  fi
done
