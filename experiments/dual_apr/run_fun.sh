#!/usr/bin/env bash
# Run from the root of this repository, after preparing the external sources.
set -euo pipefail
seed=${1:-0}
out="artifacts/fun_s$seed"
apr=${APR_ROOT:-$PWD/external/APR-EFCIL}
reference=${APR_REFERENCE:-$PWD/artifacts/official_runs}
fun=${FUN_ROOT:-$PWD/external/funlora}
if [[ ! -f "$reference/apr/seed$seed/T10.json" ]]; then
    echo "Train APR with run_apr.sh $seed before starting this pipeline." >&2
    exit 2
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$out"
# Increase the stream allocation only for full-size jobs. Seed 0 had
# already completed generation with DOPRI5 and the ordinary classifier.
sm=${FUN_SMS:-64}
cuda=(python -u -m)
small=(python -u -m)
if (( sm > 0 )); then
    cuda+=(experiments.dual_apr.limited "$sm")
    small+=(experiments.dual_apr.limited "$((sm < 48 ? sm : 48))")
fi
classifier_idle=${FUN_CLASSIFIER_IDLE_MS:-6}

generate() {
    echo "$(date -Is) generator $seed ${1:-train}"
    local stage=train extra=()
    if [[ $# -gt 0 ]]; then
        stage=$1
        extra=(--generate "$1")
    fi
    local job=("${cuda[@]}")
    if [[ $seed == 0 && $stage != rk4 ]]; then job=("${small[@]}"); fi
    "${job[@]}" experiments.dual_apr.fun_official --seed "$seed" --idle-ms 10 --official "$fun" --data "$apr/data" \
        --out "$out" "${extra[@]}" >>"$out/$stage.log" 2>&1
}

classify() {
    local arm=$1 solver=$2 repeat=$3 extra=()
    if [[ -f "$out/$arm/result.json" ]]; then return; fi
    if [[ -f "$out/$arm/resume.pt" ]]; then extra=(--resume); fi
    echo "$(date -Is) classifier $seed $arm"
    local job=("${cuda[@]}") idle=$classifier_idle
    if [[ $seed == 0 && $arm == ordinary ]]; then
        job=("${small[@]}")
        idle=10
    fi
    "${job[@]}" experiments.dual_apr.fun_classifier --seed "$seed" --idle-ms "$idle" --out "$out/$arm" \
        --data "$apr/data" --samples "$out/$solver" --repeat "$repeat" "${extra[@]}" >>"$out/$arm.log" 2>&1
}

replay() {
    local solver=$1
    echo "$(date -Is) official APR $seed $solver"
    "${cuda[@]}" experiments.dual_apr.official_replay --seed "$seed" --idle-ms "$classifier_idle" --eager \
        --official "$apr" --reference "$reference" \
        --samples "$out/$solver" --out "$out/apr_$solver" >>"$out/apr_$solver.log" 2>&1
}

generate
generate dopri5
classify ordinary dopri5 1
replay dopri5
generate rk4
classify resample rk4 1
replay rk4
classify repeat dopri5 10
classify rk4_repeat rk4 10
echo "$(date -Is) finished $seed"
