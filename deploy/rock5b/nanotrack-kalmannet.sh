#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:---show}
[[ "$mode" == --show || "$mode" == --audit || "$mode" == --benchmark ]]
observer=""
if [[ "${NANOTRACK_OBSERVER:-0}" == 1 ]]; then observer="--observer"; fi
gain_log=""
if [[ "${NANOTRACK_GAIN_LOG:-0}" == 1 ]]; then gain_log="--gain-log"; fi
seed_args=""
if (( $# > 1 )); then
    [[ $# == 6 && $2 == --seed ]] || { echo "Expected --seed X Y W H" >&2; exit 2; }
    for value in "${@:3}"; do [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2; done
    seed_args="--seed $3 $4 $5 $6"
fi
coast=${NANOTRACK_COAST_FRAMES:-60}
[[ "$coast" =~ ^[1-9][0-9]*$ ]]
clip=${NANOTRACK_CLIP:-car1.mp4}
[[ "$clip" =~ ^car[0-9]+\.(avi|mp4)$ ]]
host=radxa@10.0.0.58
remote=projects/nanotracker
model=artifacts/kalmannet
files=(nanotrack/{board,data,tracker,viewer,recovery,visdrone,kalmannet,profiling,prediction_stream,live}.py "$model"/{model.json,gain.rknn,fixtures.npz})
ssh -o BatchMode=yes "$host" "cd $remote && test -r artifacts/models/int8/head.rknn && test -r data/$clip && mkdir -p $model"
tar -cf - "${files[@]}" | ssh -o BatchMode=yes "$host" "tar -C $remote -xf -"
run=$(date -u +%Y%m%dT%H%M%SZ)-$$
if [[ "$mode" == --show ]]; then
    mkdir -p "$model/runs/$run"
    flags=()
    if [[ -n "$observer" ]]; then flags+=(--observer); fi
    if [[ -n "$gain_log" ]]; then flags+=(--gain-log); fi
    if (( $# > 1 )); then flags+=("--seed" "${@:3}"); fi
    uv run --frozen python -m nanotrack.npu_monitor --kalmannet-run "$run" --clip "$clip" --coast-frames "$coast" \
        --record-samples "$model/runs/$run/load.log" "${flags[@]}"
else
    ssh -o BatchMode=yes "$host" "cd $remote && exec .venv/bin/python -m nanotrack.kalmannet $mode --video data/$clip --coast-frames $coast $observer $gain_log $seed_args --output $model/runs/$run"
fi
mkdir -p "$model/runs"
scp -qr "$host:$remote/$model/runs/$run" "$model/runs/"
echo "Local results: $model/runs/$run"
