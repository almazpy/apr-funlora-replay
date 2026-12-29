#!/usr/bin/env bash
# Run a single matched extension. Start from the root of this repository.
set -euo pipefail
case ${1:-} in
  tinyimagenet) dataset=tinyimagenet; backbone=resnet18 ;;
  vit) dataset=cifar100; backbone=vit ;;
  cifar10) dataset=cifar10; backbone=resnet18 ;;
  resnet34) dataset=cifar100; backbone=resnet34 ;;
  *) echo "usage: $0 {tinyimagenet|vit|cifar10|resnet34} [seed]" >&2; exit 2 ;;
esac
seed=${2:-0}
[[ "$seed" =~ ^[0-9]+$ ]]
root="$PWD"
out="$root/artifacts/transfer/${dataset}_${backbone}_s$seed"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9 || exit 75
apr=$(realpath "${APR_ROOT:-$root/external/APR-EFCIL}")
data=$(realpath "${CIFAR_DATA:-$apr/data}")
fun=${FUN_ROOT:-$root/external/funlora}
pool=${C100_POOL:-$root/artifacts/fun_s$seed/rk4}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cuda=(python -u -m)
if [[ ${FUN_SMS:-64} != 0 ]]; then cuda+=(experiments.dual_apr.limited "${FUN_SMS:-64}"); fi
common=(--dataset "$dataset" --backbone "$backbone" --data "$data" --seed "$seed")
record() { echo "$(date -Is) $*" | tee -a "$out/progress.log"; }
trap 'record "failed (line $LINENO)"' ERR
fit() {
    record "$1"
    (cd "$apr"; "${cuda[@]}" experiments.apr_cifar100.official.extension "${common[@]}" \
        --out "$out" --arm "$1" --pool "$pool" --idle-ms 6) >> "$out/$1.console.log" 2>&1
}
if [[ "$dataset" != cifar100 ]]; then
    pool="$out/generator/rk4"
    gen=(experiments.dual_apr.fun_official --dataset "$dataset" --data "$data" --seed "$seed"
        --out "$out/generator" --official "$fun" --idle-ms 10)
    if [[ "$dataset" == tinyimagenet ]]; then
        gen+=(--microbatch "${TINY_MICROBATCH:-32}")
        test "$data/tiny-imagenet-200" -ef "$apr/data/tiny-imagenet-200"
    fi
    record "generator"
    "${cuda[@]}" "${gen[@]}" >> "$out/generator.log" 2>&1
    record "rk4"
    "${cuda[@]}" "${gen[@]}" --generate rk4 >> "$out/rk4.log" 2>&1
else
    pool=$(realpath "$pool")
fi
test -s "$pool/metadata.json"
fit apr
fit apr_rk4
if [[ ! -s "$out/resample/result.json" ]]; then
    record "resample"
    resume=()
    if [[ -f "$out/resample/resume.pt" ]]; then resume=(--resume); fi
    "${cuda[@]}" experiments.dual_apr.fun_classifier "${common[@]}" --samples "$pool" \
        --out "$out/resample" --repeat 1 --idle-ms 6 "${resume[@]}" >> "$out/fresh.log" 2>&1
fi
fit joint
record "audit"
CUDA_VISIBLE_DEVICES="" python -m experiments.dual_apr.transfer_report \
    --source "$out" --pool "$pool" --out "$out/checked"
record "complete"
