#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
base=artifacts/sglatrack/tuning
read -r run candidate decoder < "$base/selected-playback"
[[ "$run" =~ ^[0-9]{8}T[0-9]{6}Z$ && "$candidate" =~ ^c[0-9]{2}$ ]]
host=radxa@10.0.0.58
remote=projects/nanotracker/$base/$run
ssh -o BatchMode=yes "$host" "test -s $remote/candidates/$candidate/tracker.rknn"
tar -cf - sglatrack/kalman_demo.py sglatrack/tuning/{board,display,patches,stream}.py nanotrack/viewer.py | ssh "$host" "tar -C $remote -xf -"
exec uv run --frozen python -m nanotrack.npu_monitor --sglatrack-study "$run" --candidate "$candidate" --kalman --coast-frames "${SGLATRACK_COAST_FRAMES:-15}"
