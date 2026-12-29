""" Dry run on the real rover: plan the map, then drive it over USB serial, waiting for Enter at every pick.

    python -m walle_planner.run_mission maps/atrium.yaml --port /dev/tty.usbmodem1103

Before starting: tracks clear, RC transmitter ON (it is the kill switch), E-stop in reach, spotter in place,
robot at the map's home point facing --start-heading-deg (90 = map north). Ctrl+C sends STOP and quits.
Everything (plan, events, every byte on the wire) goes to a JSON-lines log for the DR3 data.
"""
import argparse
import dataclasses
import datetime
import json
import math
from pathlib import Path
import sys

import yaml

from walle_planner.cli import summary as plan_summary
from walle_planner.config import ConfigError, load_config
from walle_planner.executive import DriveCalibration, Executive, ExecutiveError, ExecutiveSettings
from walle_planner.hardware import DeadReckoningPose, RealClock, SerialLink
from walle_planner.planner import PlanError, plan_mission
from walle_planner.protocol import Cmd
from walle_planner.world import MapError, load_world

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
DEFAULT_CALIBRATION = REPO_ROOT / "config" / "drive_calibration.yaml"

CHECKLIST = """Safety checklist
  [ ] area clear, spotter in place
  [ ] firmware built with BENCH_TEST_NO_RC = 0 (otherwise the RC kill switch does nothing, I-32)
  [ ] RC transmitter ON and in autonomous mode (RC loss = FAILSAFE stop)
  [ ] E-stop within reach
  [ ] robot on the home mark, facing the start heading
  [ ] arm parked (or not mounted)"""


def load_calibration(path: Path) -> DriveCalibration :
    """ config/drive_calibration.yaml from the calibration tool; the built-in guesses if the file doesn't exist yet. """
    if not path.exists() :
        return DriveCalibration()
    data = yaml.safe_load(path.read_text(encoding = "utf-8")) or {}
    return DriveCalibration(
        forward_mps_per_pct = float(data.get("forward_mps_per_pct", DriveCalibration.forward_mps_per_pct)),
        turn_dps_per_pct = float(data.get("turn_dps_per_pct", DriveCalibration.turn_dps_per_pct)),
    )


def main(argv=None, input_fn = input, link = None, clock = None) -> int :
    """ link / clock default to the real serial port and wall clock; tests pass the simulator's. """
    parser = argparse.ArgumentParser(prog = "walle_planner.run_mission", description = "Dry run a mission on the rover.")
    parser.add_argument("map", type = Path)
    parser.add_argument("--port", required = link is None, help = "serial port of the Nucleo, e.g. /dev/tty.usbmodem1103")
    parser.add_argument("--baud", type = int, default = 115200)
    parser.add_argument("--config", type = Path, default = DEFAULT_CONFIG)
    parser.add_argument("--calibration", type = Path, default = DEFAULT_CALIBRATION)
    parser.add_argument("--drive-speed", type = int, default = 30)
    parser.add_argument("--turn-speed", type = int, default = 30)
    parser.add_argument("--approach-speed", type = int, default = 15)
    parser.add_argument("--start-heading-deg", type = float, default = 90.0)
    parser.add_argument("--log", type = Path, default = None)
    args = parser.parse_args(argv)

    try :
        cfg = load_config(args.config)
        world = load_world(args.map)
        plan = plan_mission(cfg, world)
    except (ConfigError, MapError, PlanError) as err :
        print(f"error: {err}", file = sys.stderr)
        return 2
    calibration = load_calibration(args.calibration)
    settings = ExecutiveSettings(drive_speed_pct = args.drive_speed, turn_speed_pct = args.turn_speed,
                                 approach_speed_pct = args.approach_speed)
    print(plan_summary(plan))
    print(f"calibration: {calibration.forward_mps_per_pct:.5f} m/s per %, {calibration.turn_dps_per_pct:.3f} deg/s per %"
          + ("" if args.calibration.exists() else "   (NOT CALIBRATED: built-in guesses)"))
    print(CHECKLIST)
    if input_fn("Type GO to start: ").strip() != "GO" :
        print("not started")
        return 1

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.log or REPO_ROOT / "out_tmp" / f"run-{stamp}.jsonl"
    log_path.parent.mkdir(parents = True, exist_ok = True)
    clock = clock or RealClock()
    with log_path.open("w", encoding = "utf-8") as log :
        def write(kind, **data) :
            log.write(json.dumps({"t": round(clock.now(), 4), "kind": kind, **data}, default = str) + "\n")

        write("setup", map = str(args.map), config = str(args.config), calibration = dataclasses.asdict(calibration),
              settings = dataclasses.asdict(settings), order = plan.tour.item_ids, port = args.port)
        link = link or SerialLink(args.port, args.baud)
        link.on_bytes = lambda direction, data : write(direction, hex = data.hex())
        pose = DeadReckoningPose((world.home.x_m, world.home.y_m, math.radians(args.start_heading_deg)), calibration)
        total = len(plan.tour.item_ids)
        picks = []

        def on_pick(item_id, estimated) :
            picks.append(item_id)
            answer = input_fn(f"[{len(picks)}/{total}] stopped at {item_id}, estimate ({estimated[0]:.2f}, {estimated[1]:.2f}). "
                              "Measure, then Enter to continue (q = abort): ")
            write("operator", item = item_id, answer = answer)
            if answer.strip().lower() == "q" :
                raise KeyboardInterrupt

        executive = Executive(cfg, world, plan, link, clock, pose, calibration = calibration, settings = settings,
                              on_pick = on_pick)
        code = 0
        try :
            result = executive.run()
            print(f"done: picked {len(result.picked)}/{total}, skipped {len(result.skipped)}, home "
                  f"{'yes' if result.returned_home else 'NO'}, commands {result.commands}, resends {result.resends}, "
                  f"detours {result.detours}, false stops {result.false_stops}")
        except KeyboardInterrupt :
            print("\nstopping")
            code = 130
        except ExecutiveError as err :
            print(f"error: {err}", file = sys.stderr)
            code = 3
        finally :
            if code != 0 :
                try :
                    executive.command(Cmd.STOP, 0, 0)
                except ExecutiveError as err :
                    print(f"STOP not confirmed ({err}): use the RC transmitter or the E-stop", file = sys.stderr)
            for t, kind, details in executive.result.events :
                write("event", event = kind, at = t, **details)
            close = getattr(link, "close", None)
            if close is not None :
                close()
    print(f"log: {log_path}")
    return code


if __name__ == "__main__" :
    sys.exit(main())
