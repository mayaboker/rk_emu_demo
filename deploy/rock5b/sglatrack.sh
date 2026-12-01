#!/usr/bin/env bash
# Install a verified, versioned payload alongside the existing ROCK 5B environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
study=artifacts/sglatrack/tuning
if [[ -f "$study/request" || "${SGLATRACK_STUDY:-}" == build ]]; then
    rm -f -- "$study/request"
    exec bash deploy/rock5b/sglatrack-study.sh
fi
if [[ -f "$study/followup-request" || "${SGLATRACK_STUDY:-}" == followup ]]; then
    rm -f -- "$study/followup-request"
    exec bash deploy/rock5b/sglatrack-study.sh followup
fi
if [[ -s "$study/selected-playback" && "${SGLATRACK_ORIGINAL:-0}" != 1 ]]; then
    read -r run candidate decoder < "$study/selected-playback"
    flags=()
    case "$decoder" in
        sequential) flags+=(--sequential) ;;
        pipeline) flags+=(--sequential --pipeline) ;;
    esac
    if [[ -n "${SGLATRACK_TURBO_STUDY:-}" ]]; then
        exec uv run --frozen python -m nanotrack.npu_monitor --sglatrack-study "$run" \
            --turbo-study "$SGLATRACK_TURBO_STUDY" --record-samples "$study/$SGLATRACK_TURBO_STUDY.samples"
    fi
    exec uv run --frozen python -m nanotrack.npu_monitor --sglatrack-study "$run" --candidate "$candidate" "${flags[@]}"
fi
host=radxa@10.0.0.58
ssh_board=(ssh -o BatchMode=yes -o ConnectTimeout=8 "$host")
"${ssh_board[@]}" 'cd ~/projects/nanotracker && .venv/bin/python -c "import cv2, numpy, rknnlite.api"'
base=artifacts/sglatrack
if [[ ! -s "$base/fixtures/models.json" || ! -s "$base/fixtures/fp16.npz" || ! -s "$base/fixtures/mixed.npz" ]]; then
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m sglatrack.board_fixtures
fi
files=(nanotrack/{__init__,board,data,tracker,viewer,profiling}.py sglatrack/{__init__,tracker,board}.py
       deploy/rock5b/vendor/librknnrt.so data/car1.mp4 data/anno/UAV123_10fps/car1_{1,2,3}.txt
       "$base"/models/{fp16,mixed}/*.rknn "$base"/fixtures/{models.json,fp16.npz,mixed.npz}
       "$base/car1/onnx/summary.json")
tmpdir=$(mktemp -d)
trap 'rm -rf -- "$tmpdir"' EXIT
sha256sum "${files[@]}" > "$tmpdir/SHA256SUMS"
read -r release _ < <(sha256sum "$tmpdir/SHA256SUMS")
parent='~/projects/nanotracker/artifacts/sglatrack/releases'
dest="$parent/$release"
if ! "${ssh_board[@]}" "test -f $dest/SHA256SUMS"; then
    tar -cf - "${files[@]}" -C "$tmpdir" SHA256SUMS | "${ssh_board[@]}" "
        set -eu
        mkdir -p $parent
        stage=\$(mktemp -d $parent/.incoming.XXXXXXXX)
        trap 'rm -rf -- \"\$stage\"' EXIT
        tar -xf - -C \"\$stage\"
        (cd \"\$stage\" && sha256sum --quiet -c SHA256SUMS)
        mv -T \"\$stage\" $dest || test -f $dest/SHA256SUMS"
fi
"${ssh_board[@]}" "cd $dest && sha256sum --quiet -c SHA256SUMS && flock .selection.lock sh -ec 'test -s artifacts/sglatrack/board/selected.json || ~/projects/nanotracker/.venv/bin/python -u -m sglatrack.board'"
echo "Board results: $dest/artifacts/sglatrack/board/"
uv run --frozen python -m nanotrack.npu_monitor --sglatrack-release "$release"
