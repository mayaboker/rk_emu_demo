"""Play NanoTrack over SSH and plot the RK3588 driver's per-core utilization."""
import argparse
import os
import re
import select
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import ExitStack

import cv2
import numpy as np

HOST = "radxa@10.0.0.58"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=2"]
TITLE = "ROCK 5B - NPU utilization"
READY = b"NANOTRACK_SAMPLER_READY"
LOAD = re.compile(r"Core\s*([012])\s*:\s*(\d+)\s*%", re.I)
# Keep sudo's ticket and password prompt on the same remote pseudo-terminal.
# Only cat needs privilege. /proc/uptime timestamps the sample on the board.
SAMPLER = """
set -e
sudo -v
printf '\\nNANOTRACK_SAMPLER_READY\\n'
while :; do
    read -r seconds rest < /proc/uptime
    load=$(sudo -n cat /sys/kernel/debug/rknpu/load)
    cpu=""
    if [ "${include_cpu:-0}" = 1 ]; then
        read -r cpu < /proc/stat
        cpu=" | $cpu"
    fi
    printf '%s %s%s\\n' "$seconds" "$load" "$cpu"
    sleep 0.25
done
"""
PLAY = "cd ~/projects/nanotracker && exec .venv/bin/python -m nanotrack.board --show"


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def parse_sample(line):
    timestamp, _, raw = line.partition(" ")
    pairs = LOAD.findall(raw)
    values = {int(k): int(v) for k, v in pairs}
    if len(pairs) != 3 or set(values) != {0, 1, 2} or max(values.values()) > 100:
        raise ValueError(f"Invalid rknpu sample or sampler error: {line}")
    return float(timestamp), tuple(values[i] for i in range(3))


def cpu_counters(raw):
    name, *fields = raw.split()
    if name != "cpu" or len(fields) < 8:
        raise ValueError(f"Invalid board CPU counters: {raw}")
    # Guest time is already included in user/nice. Idle and iowait count as idle.
    ticks = [int(value) for value in fields[:8]]
    return sum(ticks), ticks[3] + ticks[4]


def cpu_percent(previous, current):
    total = current[0] - previous[0]
    idle = current[1] - previous[1]
    if total <= 0 or not 0 <= idle <= total:
        return None
    return round(100 * (total - idle) / total)


def draw(samples):
    canvas = np.full((320, 740, 3), 28, np.uint8)
    left, right, top, bottom = 56, 710, 58, 260
    end, latest = samples[-1]
    start = max(0, end - 30)
    colors = [(90, 220, 95), (50, 175, 255), (250, 170, 110)]

    def label(text, x, y, color=(220, 220, 220)):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)

    for percent in (0, 25, 50, 75, 100):
        y = bottom - round((bottom-top)*percent/100)
        cv2.line(canvas, (left, y), (right, y), (60, 60, 60))
        label(f"{percent}%", 4, y+5)
    names = ["NPU 0", "NPU 1", "NPU 2"]
    if len(latest) == 4:
        colors.append((220, 145, 240))
        names.append("Board CPU")
    for core, (name, color) in enumerate(zip(names, colors)):
        label(f"{name}  {latest[core]}%", left + core*165, 32, color)
        points = [(left + round((t-start)*(right-left)/30),
                   bottom - round(values[core]*(bottom-top)/100))
                  for t, values in samples if t >= start]
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, points[-1], 3, color, -1)
    label(f"{start:.0f} s", left, 288)
    label("Elapsed board time", 305, 288)
    label(f"{start+30:.0f} s", right-42, 288)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Show board playback and live RK3588 utilization")
    parser.add_argument("--sglatrack-release", help="Verified SGLATrack deployment SHA-256")
    parser.add_argument("--sglatrack-study", help="Timestamped SGLATrack benchmark deployment")
    parser.add_argument("--sample-file", help="Follow an already authorized live board sampler")
    parser.add_argument("--record-samples", help="Save raw board samples without authentication prompts")
    parser.add_argument("--candidate", help="Play a single measured study candidate")
    parser.add_argument("--followup", action="store_true", help="Run the sequential-decoder benchmark")
    parser.add_argument("--sequential", action="store_true", help="Use the validated sequential decoder")
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--turbo-study", help="Name of the new hardware study")
    parser.add_argument("--kalman", action="store_true", help="Show the gated Kalman comparison for a study candidate")
    parser.add_argument("--coast-frames", type=int, help="Prediction-only frames in the Kalman demo")
    parser.add_argument("--kalmannet-run", help="Run ID for the NanoTrack + KalmanNet viewer")
    parser.add_argument("--gain-log", action="store_true", help="Save KalmanNet per-frame diagnostics")
    parser.add_argument("--observer", action="store_true")
    parser.add_argument("--seed", nargs=4, type=float)
    parser.add_argument("--clip", default="car1.mp4")
    args = parser.parse_args()
    if not re.fullmatch(r"car[0-9]+[.](avi|mp4)",args.clip):
        parser.error("Invalid dataset clip")
    if args.kalmannet_run and not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9]+", args.kalmannet_run):
        parser.error("Invalid KalmanNet run ID")
    if args.coast_frames is None:
        args.coast_frames = 60 if args.kalmannet_run else 15
    if (args.kalman or args.kalmannet_run) and args.coast_frames < 1:
        parser.error("--coast-frames must be positive")
    if args.kalman and (not args.candidate or args.pipeline or args.sequential or args.followup or args.turbo_study):
        parser.error("--kalman needs a single candidate and uses its own pipelined viewer")
    if args.turbo_study and not re.fullmatch(r"turbo-[0-9]{8}T[0-9]{6}Z", args.turbo_study):
        parser.error("Invalid turbo study ID")
    if args.candidate and (not args.sglatrack_study or not re.fullmatch(r"c[0-9]{2}", args.candidate)):
        parser.error("A measured candidate and its study ID are required")
    if args.sglatrack_study and not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", args.sglatrack_study):
        parser.error("Invalid study ID")
    play = PLAY
    sampler_command = SAMPLER
    title = TITLE
    if args.sglatrack_release:
        if not re.fullmatch(r"[0-9a-f]{64}", args.sglatrack_release):
            parser.error("invalid deployment SHA-256")
        sampler_command = "include_cpu=1\n" + SAMPLER
        title = "ROCK 5B - SGLATrack CPU and NPU utilization"
        play = (f"cd ~/projects/nanotracker/artifacts/sglatrack/releases/{args.sglatrack_release} "
                "&& exec ~/projects/nanotracker/.venv/bin/python -m sglatrack.board --show")
    if args.sglatrack_study:
        sampler_command = "include_cpu=1\n" + SAMPLER
        title = "ROCK 5B - SGLATrack CPU and NPU utilization"
        env = "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 " if args.kalman else ""
        module = "sglatrack.kalman_demo" if args.kalman else "sglatrack.tuning.board"
        play = (f"cd ~/projects/nanotracker/artifacts/sglatrack/tuning/{args.sglatrack_study} "
                f"&& exec {env}~/projects/nanotracker/.venv/bin/python -u -m {module}")
        if args.candidate:
            play += f" --candidate {args.candidate}"
        if args.kalman:
            play += f" --coast-frames {args.coast_frames}"
        if args.pipeline:
            play += " --pipeline"
        if args.turbo_study:
            play += f" --turbo-study {args.turbo_study}"
        if args.followup:
            play += " --followup"
        if args.sequential:
            play += " --sequential"
    if args.kalmannet_run:
        sampler_command = "include_cpu=1\n" + SAMPLER
        title = "ROCK 5B - NanoTrack + KalmanNet CPU and NPU utilization"
        play = ("cd ~/projects/nanotracker && exec .venv/bin/python -u -m nanotrack.kalmannet "
                f"--show --video data/{args.clip} --coast-frames {args.coast_frames} --output artifacts/kalmannet/runs/{args.kalmannet_run}")
        if args.observer:
            play += " --observer"
        if args.gain_log:
            play += " --gain-log"
        if args.seed:
            play += " --seed " + " ".join(map(str, args.seed))
    print(f"Connecting to {HOST}.", flush=True)
    if not args.sample_file:
        print("Enter the board sudo password in this terminal when prompted.", flush=True)
    with ExitStack() as cleanup:
        sample_command = (["tail", "-s", "0.1", "-n", "0", "-f", args.sample_file] if args.sample_file
                          else [*SSH, "-tt", HOST, sampler_command])
        sampler = subprocess.Popen(sample_command, stdout=subprocess.PIPE)
        cleanup.callback(sampler.stdout.close)
        cleanup.callback(stop, sampler)
        stream = sampler.stdout.fileno()
        # Relay sudo's unterminated password prompt immediately. SSH handles terminal echo.
        line = bytearray()
        while not args.sample_file and not (line.endswith(b"\n") and line.strip() == READY):
            char = os.read(stream, 1)
            if not char:
                raise RuntimeError("SSH sampler exited before authentication completed")
            sys.stdout.buffer.write(char)
            sys.stdout.buffer.flush()
            if line.endswith(b"\n"):
                line.clear()
            line.extend(char)
        recording = cleanup.enter_context(open(args.record_samples, "x", buffering=1)) if args.record_samples else None
        buf = b""
        samples = deque(maxlen=160)
        first = player = previous_cpu = None
        last_received = time.monotonic()
        while True:
            if player is not None and player.poll() is not None:
                if player.returncode:
                    raise RuntimeError(f"SSH playback exited with status {player.returncode}")
                return
            if select.select([stream], [], [], 0.05)[0]:
                chunk = os.read(stream, 8192)
                if not chunk:
                    raise RuntimeError("NPU sampler disconnected")
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    if not raw.strip():
                        continue
                    sample = raw.decode(errors="replace").strip()
                    npu, _, cpu = sample.partition(" | ")
                    timestamp, values = parse_sample(npu)
                    if recording is not None:
                        print(sample, file=recording)
                    if args.sglatrack_release or args.sglatrack_study or args.kalmannet_run:
                        current = cpu_counters(cpu)
                        percent = cpu_percent(previous_cpu, current) if previous_cpu is not None else None
                        previous_cpu = current
                        if percent is None:
                            continue
                        values += (percent,)
                    if first is None:
                        print(f"First driver sample: {sample}", flush=True)
                        first = timestamp
                        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
                        cleanup.callback(cv2.destroyAllWindows)
                    samples.append((timestamp-first, values))
                    last_received = time.monotonic()
                    cv2.imshow(title, draw(samples))
                    if player is None and timestamp-first >= 2:
                        player = subprocess.Popen([*SSH, "-XC" if args.kalman else "-X", "-tt", HOST, play], stdin=subprocess.DEVNULL)
                        cleanup.callback(stop, player)
            if time.monotonic() - last_received > 5:
                raise RuntimeError("No NPU samples received for five seconds")
            if samples and (cv2.waitKey(1) & 255 in (27, ord("q")) or
                            cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1):
                return


if __name__ == "__main__":
    def cancel(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGHUP, cancel)
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
