#!/usr/bin/env bash
# Invoked by the SGLATrack playback task for a requested unattended campaign.
set -euo pipefail
base=artifacts/sglatrack/tuning
host=radxa@10.0.0.58
if [[ "${1:-}" == followup ]]; then
    read -r run < "$base/run-id"
else
    run=$(date -u +%Y%m%dT%H%M%SZ)
    echo "$run" > "$base/run-id"
fi
[[ "$run" =~ ^[0-9]{8}T[0-9]{6}Z$ ]]
dest="projects/nanotracker/artifacts/sglatrack/tuning/$run"
if [[ "${1:-}" != followup ]]; then
    # Resolve an installed release with the same video, annotations and model hashes.
    checks=$(sha256sum data/car1.mp4 data/anno/UAV123_10fps/car1_{1,2,3}.txt artifacts/sglatrack/fixtures/models.json)
    release=$(ssh "$host" "for src in ~/projects/nanotracker/artifacts/sglatrack/releases/*; do
        if (cd \"\$src\" && echo '$checks' | sha256sum --status -c -); then basename \"\$src\"; exit 0; fi
    done; echo 'Deploy the original SGLATrack board release first.' >&2; exit 1")
    [[ "$release" =~ ^[0-9a-f]{64}$ ]]
    ssh "$host" "set -e; src=\$HOME/projects/nanotracker/artifacts/sglatrack/releases/$release; mkdir -p $dest; cd $dest; cp -r \"\$src/nanotrack\" \"\$src/sglatrack\" \"\$src/deploy\" .; ln -s \"\$src/data\" data; ln -s \"\$src/artifacts\" artifacts; mkdir -p sglatrack/tuning candidates"
    scp -q sglatrack/tracker.py "$host:$dest/sglatrack/"
    scp -q nanotrack/data.py "$host:$dest/nanotrack/"
    scp -q sglatrack/tuning/{board,stream,patches,display}.py "$host:$dest/sglatrack/tuning/"
    for dir in "$base"/c[0-9][0-9]; do
        name=$(basename "$dir")
        tar -cf - -C "$dir" tracker.rknn model.json | ssh "$host" "mkdir -p $dest/candidates/$name && tar -xf - -C $dest/candidates/$name"
    done
fi
flags=()
if [[ "${1:-}" == followup ]]; then flags+=(--followup); fi
if [[ -n "${SGLATRACK_LIVE_SAMPLES:-}" ]]; then
    samples="$SGLATRACK_LIVE_SAMPLES"
    flags+=(--sample-file "$samples")
elif [[ -f "$base/reuse-live-sampler" ]]; then
    samples="$base/samples.live"
    flags+=(--sample-file "$samples")
else
    samples="$base/$run-${1:-build}.samples"
    flags+=(--record-samples "$samples")
fi
uv run --frozen python -m nanotrack.npu_monitor --sglatrack-study "$run" "${flags[@]}"
mkdir -p "$base/$run"
scp -qr "$host:$dest/results/." "$base/$run/"
if [[ "${1:-}" == followup && -f "$base/$run-build.samples" && "$samples" != "$base/$run-build.samples" ]]; then
    cat "$base/$run-build.samples" "$samples" > "$base/$run-all.samples"
    samples="$base/$run-all.samples"
fi
uv run --frozen python -m sglatrack.tuning.report "$base/$run" "$samples" "$base"
