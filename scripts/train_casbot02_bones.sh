#!/usr/bin/env bash
# Train CASBOT02 on the frozen cpu9 BONES selection plus X1 and YELLOW.
set -euo pipefail
cd "$(dirname "$0")/.."
old_repo=${SUPERMIMIC_ROOT:-"$HOME/Desktop/SuperMimic-Reproduced"}
export PYTHON=${PYTHON:-"$old_repo/.venv/bin/python"}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-"$PWD/.cache/inductor"}

base=data/casbot02_bones_cpu9_tracking
x1_cache=${base}_x1
cache=${x1_cache}_yellow
profile=partymimic
default_run=logs/casbot02_bones_cpu9_x1_yellow
if [[ ${1:-} == --supermimic ]]; then
    shift
    profile=supermimic
    default_run=${default_run}_supermimic
fi
run=${1:-$default_run}
if (( $# )); then shift; fi
usage() {
    echo "Usage: bash scripts/train_casbot02_bones.sh [--supermimic] [--prepare-only | new-run-directory [--iterations TOTAL] [--contact_reward WEIGHT] [--com_body LINK] [--init last.pt | --resume last.pt]]" >&2
    exit 2
}
if [[ "$run" == --prepare-only ]]; then
    (( $# == 0 )) || usage
elif [[ "$run" == -* ]]; then
    usage
fi
train_args=("$@")
weights_mode=
while (( $# )); do
    case "$1" in
        --iterations) [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage ;;
        --contact_reward) [[ ${2:-} =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || usage ;;
        --com_body) [[ -n ${2:-} && $2 != -* ]] || usage ;;
        --init|--resume)
            [[ -z "$weights_mode" && -f ${2:-} ]] || usage
            weights_mode=$1 ;;
        *) usage ;;
    esac
    shift 2
done
snapshot="$base.csv"
base_digest=687af5bab3c0f7ce86e644fa957be61ba7d58a5af1f38eccadcadcbb6fe03408
x1_digest=286f07ef959cbe5c8f8c306e508b945403e2614ddf7014b827ddb5e8cbde52e1
x1_manifest_digest=e5bf3bceb35d61440ce7a5fc9490685909e4946af895485161cf07e3f22160ee
yellow_name='YELLOW双键盘版_100hz.npz'
yellow_digest=48c2b415b9c3fc6a2af2def2cdf65949f90bfc99799a96a5d76049cd00a10899
training_digest=ab8d7a4bd8b438c3c4d088312da1795dcb174d52ed13c30c484d678fd3b52d9b
check_digest() { printf '%s  %s\n' "$1" "$2" | sha256sum --check --status; }
mkdir -p data
exec 8>"data/.casbot02_bones_prepare.lock"
flock 8
if [[ ! -f "$cache/motion_index.json" && ! -f "$x1_cache/motion_index.json" ]]; then
    x1="$old_repo/data/npz/lafan1_casbot02_codex/X1_1000HZ.npz"
    check_digest "$x1_digest" "$x1" || { echo "Unexpected X1 source: $x1" >&2; exit 1; }
    if [[ ! -f "$base/motion_index.json" ]]; then
        if [[ ! -f "$snapshot" ]]; then
            stage=$(mktemp "$base.XXXXXXXX.csv")
            trap 'rm -f -- "$stage"' EXIT
            gzip -dc manifests/casbot02_bones_cpu9_tracking.csv.gz > "$stage"
            check_digest "$base_digest" "$stage"
            mv "$stage" "$snapshot"
            trap - EXIT
        fi
        check_digest "$base_digest" "$snapshot" || { echo "Unexpected cpu9 manifest: $snapshot" >&2; exit 1; }
        bones="$old_repo/data/npz/bones_seed_casbot02_3mm"
        fallback=data/casbot02_bones_cpu9_shared_fallback
        if [[ ! -d "${bones}_shared_npz" || ! -d "$fallback" ]]; then fallback="$bones"; fi
        "$PYTHON" tools/data/prepare_casbot02.py --src "${bones}_shared_npz" \
            --fallback-src "$fallback" --manifest "$snapshot" --out "$base" --packed
    fi
    check_digest "$base_digest" "$base/manifest.csv" || { echo "Unexpected cached cpu9 manifest" >&2; exit 1; }
    "$PYTHON" tools/data/prepare_casbot02.py --extend-packed "$base" --append-clip "$x1" --out "$x1_cache"
fi
if [[ ! -f "$cache/motion_index.json" ]]; then
    check_digest "$x1_manifest_digest" "$x1_cache/manifest.csv" || { echo "Unexpected BONES + X1 manifest" >&2; exit 1; }
    (
        yellow="deployment/rl_controller/config/model/partymimic_casbot02/motion_bank/$yellow_name"
        if [[ ! -f "$yellow" ]]; then
            yellow_stage=$(mktemp -d)
            trap 'rm -rf -- "$yellow_stage"' EXIT
            "$PYTHON" tools/data/prepare_casbot02.py --src "$old_repo/data/npz/casbot02_band" \
                --out "$yellow_stage/shared" --clips "${yellow_name%.npz}"
            yellow="$yellow_stage/shared/$yellow_name"
        fi
        check_digest "$yellow_digest" "$yellow" || { echo "Unexpected YELLOW source: $yellow" >&2; exit 1; }
        "$PYTHON" tools/data/prepare_casbot02.py --extend-packed "$x1_cache" --append-clip "$yellow" --out "$cache"
    )
fi
check_digest "$training_digest" "$cache/manifest.csv" || { echo "Unexpected BONES + X1 + YELLOW manifest" >&2; exit 1; }
check_digest "$yellow_digest" "$cache/supplements/$yellow_name" || { echo "Unexpected YELLOW reference in $cache" >&2; exit 1; }
if [[ "$profile" == supermimic ]]; then
    bones="$old_repo/data/npz/bones_seed_casbot02_3mm"
    x1="$old_repo/data/npz/lafan1_casbot02_codex/X1_1000HZ.npz"
    check_digest "$x1_digest" "$x1" || { echo "Unexpected X1 source: $x1" >&2; exit 1; }
    "$PYTHON" tools/data/prepare_casbot02_velocities.py --cache "$cache" \
        --source "${bones}_shared_npz" --source data/casbot02_bones_cpu9_shared_fallback --source "$bones" \
        --clip "$x1" --clip "$cache/supplements/$yellow_name"
fi
exec 8>&-
if [[ "$run" == --prepare-only ]]; then
    echo "Ready: $cache"
    exit 0
fi

mkdir -p "$run"
exec 9>"$run/.train.lock"
flock -n 9 || { echo "Another training process owns $run" >&2; exit 1; }
if [[ -e "$run/args.json" || -e "$run/stdout.log" ]]; then
    echo "Training output already exists at $run. Supply a new run directory." >&2
    exit 1
fi
# Use the original CASBOT02 command-delay range. All other hyperparameters follow upstream.
"$PYTHON" -u -m partymimic.train --robot casbot02 --motion_dir "$cache" --log_dir "$run" \
    --motion_device cpu --act_lag 0,2 --control_profile "$profile" "${train_args[@]}" 2>&1 | tee "$run/stdout.log"
