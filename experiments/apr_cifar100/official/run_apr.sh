#!/usr/bin/env bash
# Run from the project root. Upstream paths are relative to the APR checkout.
set -euo pipefail
apr=${APR_ROOT:-$PWD/external/APR-EFCIL}
reference=$(realpath -m "${APR_REFERENCE:-$PWD/artifacts/official_runs}")
seeds=("$@")
if (( $# == 0 )); then seeds=(0 1000 2000); fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd "$apr"
python -u -m experiments.apr_cifar100.official.reproduce --root "$reference" --seeds "${seeds[@]}"
python -u -m experiments.apr_cifar100.official.baseline --root "$reference" --seeds "${seeds[@]}"
