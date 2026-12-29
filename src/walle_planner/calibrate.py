""" Floor calibration: how far / how much the rover really moves per speed % per second.

    python -m walle_planner.calibrate --port /dev/tty.usbmodem1103 drive --speed 30 --seconds 5
    python -m walle_planner.calibrate --port /dev/tty.usbmodem1103 turn  --speed 30 --seconds 3

Each run drives one timed command, asks you for what you measured (tape measure / protractor), prints the rate and
appends it to out_tmp/calibration_runs.csv. With --save, writes the mean of all runs of that kind to
config/drive_calibration.yaml, which run_mission.py reads. Do 3 runs at each of 3 speeds (e.g. 20, 30, 50 %):
if the rate per % changes with speed, the drive isn't linear and a single number won't do (tell the team).
"""
import argparse
import csv
import datetime
from pathlib import Path
import statistics
import sys

import yaml

from walle_planner.executive import CommandChannel, ExecutiveError, ExecutiveSettings
from walle_planner.hardware import RealClock, SerialLink
from walle_planner.protocol import Cmd, Status

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_CSV = REPO_ROOT / "out_tmp" / "calibration_runs.csv"
CALIBRATION = REPO_ROOT / "config" / "drive_calibration.yaml"
KEYS = {"drive": "forward_mps_per_pct", "turn": "turn_dps_per_pct"}


def rate(kind: str, measured: float, speed: int, elapsed_ms: int) -> float :
    """ metres (drive) or degrees (turn) per second per speed %. """
    if speed <= 0 or elapsed_ms <= 0 :
        raise ValueError("speed and elapsed time must be > 0")
    return measured / (speed * elapsed_ms / 1000.0)


def save_mean(kind: str, runs_csv: Path = RUNS_CSV, calibration: Path = CALIBRATION) -> float :
    """ Mean rate of every recorded run of this kind, written into the calibration file (other key kept). """
    with runs_csv.open(encoding = "utf-8") as f :
        rates = [float(row["rate"]) for row in csv.DictReader(f) if row["kind"] == kind]
    if not rates :
        raise ValueError(f"no {kind} runs recorded in {runs_csv}")
    data = yaml.safe_load(calibration.read_text(encoding = "utf-8")) if calibration.exists() else {}
    data = data or {}
    data[KEYS[kind]] = statistics.mean(rates)
    data[KEYS[kind].replace("_per_pct", "_runs")] = len(rates)
    data["updated"] = datetime.date.today().isoformat()
    calibration.write_text("# Written by walle_planner.calibrate. Measured on the floor, not guessed.\n"
                           + yaml.safe_dump(data, sort_keys = True), encoding = "utf-8")
    return data[KEYS[kind]]


def main(argv=None, input_fn = input, link = None, clock = None) -> int :
    parser = argparse.ArgumentParser(prog = "walle_planner.calibrate")
    parser.add_argument("--port", required = link is None)
    parser.add_argument("--baud", type = int, default = 115200)
    parser.add_argument("kind", choices = sorted(KEYS))
    parser.add_argument("--speed", type = int, default = 30)
    parser.add_argument("--seconds", type = float, default = 5.0)
    parser.add_argument("--direction", choices = ("forward", "backward", "ccw", "cw"), default = None)
    parser.add_argument("--save", action = "store_true", help = "write the mean of all runs to config/drive_calibration.yaml")
    parser.add_argument("--runs-csv", type = Path, default = RUNS_CSV)
    parser.add_argument("--calibration-file", type = Path, default = CALIBRATION)
    args = parser.parse_args(argv)

    direction = args.direction or ("forward" if args.kind == "drive" else "ccw")
    cmd = {"forward": Cmd.FORWARD, "backward": Cmd.BACKWARD, "ccw": Cmd.ROTATE_CCW, "cw": Cmd.ROTATE_CW}[direction]
    if (args.kind == "drive") != (cmd in (Cmd.FORWARD, Cmd.BACKWARD)) :
        print(f"error: --direction {direction} doesn't match {args.kind}", file = sys.stderr)
        return 2
    unit = "metres" if args.kind == "drive" else "degrees"
    print(f"{args.kind}: {direction} at {args.speed} % for {args.seconds:.1f} s. Mark the start "
          f"({'a line at the front edge' if args.kind == 'drive' else 'a line along one side'}).")
    if input_fn("Type GO to move: ").strip() != "GO" :
        return 1

    if link is None :
        link = SerialLink(args.port, args.baud)
    channel = CommandChannel(link, clock or RealClock(), ExecutiveSettings())
    try :
        channel.wake()
        reply = channel.command(cmd, args.speed, int(round(args.seconds * 1000)))
    except ExecutiveError as err :
        print(f"error: {err}", file = sys.stderr)
        return 3
    if reply.status != Status.DONE :
        print(f"error: command ended with {Status(reply.status).name} (reason {reply.reason}), run not recorded",
              file = sys.stderr)
        return 3

    measured = float(input_fn(f"Ran {reply.elapsed_ms} ms. Measured {unit}: "))
    value = rate(args.kind, abs(measured), args.speed, reply.elapsed_ms)
    print(f"{value:.5f} {'m/s' if args.kind == 'drive' else 'deg/s'} per %   "
          f"(= {value * 100:.3f} {'m/s' if args.kind == 'drive' else 'deg/s'} at 100 %)")
    args.runs_csv.parent.mkdir(parents = True, exist_ok = True)
    new = not args.runs_csv.exists()
    with args.runs_csv.open("a", newline = "", encoding = "utf-8") as f :
        writer = csv.writer(f)
        if new :
            writer.writerow(["time", "kind", "direction", "speed", "elapsed_ms", "measured", "rate"])
        writer.writerow([datetime.datetime.now().isoformat(timespec = "seconds"), args.kind, direction, args.speed,
                         reply.elapsed_ms, measured, f"{value:.6f}"])
    if args.save :
        mean = save_mean(args.kind, args.runs_csv, args.calibration_file)
        print(f"saved mean {mean:.5f} to {args.calibration_file}")
    return 0


if __name__ == "__main__" :
    sys.exit(main())
