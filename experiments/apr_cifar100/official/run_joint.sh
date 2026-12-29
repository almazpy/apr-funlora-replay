#!/usr/bin/env bash
set -euo pipefail
apr=${APR_ROOT:-$PWD/external/APR-EFCIL}
out=$(realpath -m "${JOINT_OUTPUT:-$PWD/artifacts/joint}")
seeds=("$@")
if (( $# == 0 )); then seeds=(0 1000 2000); fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd "$apr"
python -u -m experiments.dual_apr.limited 64 experiments.apr_cifar100.official.joint \
    --out "$out" --seeds "${seeds[@]}"
