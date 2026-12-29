"""Tests for hardware.py (serial link, dead-reckoning pose), calibrate.py and run_mission.py.

Nothing here needs a rover: the serial link is tested on pyserial's loop:// port, and the two command-line tools
are driven against the simulated STM32 (sim.py) with scripted keyboard input.
"""

import csv
import json
import math
from pathlib import Path

import pytest
import yaml

from walle_planner import calibrate, run_mission
from walle_planner.executive import DriveCalibration
from walle_planner.grid import Grid
from walle_planner.hardware import DeadReckoningPose, SerialLink
from walle_planner.protocol import Cmd, Reply, Status
from walle_planner.sim import SimClock, SimLink, SimParams, SimRover

REPO_ROOT = Path(__file__).resolve().parents[1]
CAL = DriveCalibration(forward_mps_per_pct=0.01, turn_dps_per_pct=0.6)


# --- dead reckoning -----------------------------------------------------------------


def test_dead_reckoning_forward_and_turn_by_hand():
    pose = DeadReckoningPose((1.0, 2.0, 0.0), CAL)
    pose.on_final_reply(Cmd.FORWARD, 50, Reply(seq=1, status=Status.DONE, elapsed_ms=2000))  # 0.01 x 50 x 2 = 1.0 m east
    assert pose.pose() == pytest.approx((2.0, 2.0, 0.0))
    pose.on_final_reply(Cmd.ROTATE_CCW, 50, Reply(seq=2, status=Status.DONE, elapsed_ms=3000))  # 0.6 x 50 x 3 = 90 deg left
    assert pose.pose()[2] == pytest.approx(math.pi / 2)
    pose.on_final_reply(Cmd.BACKWARD, 25, Reply(seq=3, status=Status.DONE, elapsed_ms=2000))  # 0.5 m back = south
    assert pose.pose() == pytest.approx((2.0, 1.5, math.pi / 2))
    pose.on_final_reply(Cmd.ROTATE_CW, 50, Reply(seq=4, status=Status.DONE, elapsed_ms=6000))  # 180 deg right
    assert abs(pose.pose()[2]) == pytest.approx(math.pi / 2)


def test_dead_reckoning_uses_the_time_that_really_ran():
    pose = DeadReckoningPose((0.0, 0.0, 0.0), CAL)
    pose.on_final_reply(Cmd.FORWARD, 50, Reply(seq=1, status=Status.STOPPED_OBSTACLE, elapsed_ms=640))  # cut short
    assert pose.pose()[0] == pytest.approx(0.32)
    pose.on_final_reply(Cmd.FORWARD, 50, Reply(seq=2, status=Status.REJECTED, reason=3))  # never ran
    assert pose.pose()[0] == pytest.approx(0.32)


# --- serial link ----------------------------------------------------------------------


def test_serial_link_on_a_loopback_port():
    pytest.importorskip("serial")
    link = SerialLink("loop://")
    seen = []
    link.on_bytes = lambda direction, data: seen.append((direction, bytes(data)))
    link.write(b"\xaa\x01\x02")
    data = b""
    for _ in range(50):
        data += link.read()
        if len(data) >= 3:
            break
    assert data == b"\xaa\x01\x02"
    assert link.bytes_sent == 3 and link.bytes_received == 3
    assert ("tx", b"\xaa\x01\x02") in seen and ("rx", b"\xaa\x01\x02") in seen
    link.close()


# --- calibration -------------------------------------------------------------------------


def test_rate_maths():
    assert calibrate.rate("drive", 1.665, 30, 5000) == pytest.approx(0.0111)
    assert calibrate.rate("turn", 54.0, 30, 3000) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        calibrate.rate("drive", 1.0, 0, 1000)


def sim_rover():
    return SimRover(Grid(20.0, 20.0, 0.25, True, 0.0), (10.0, 10.0, 0.0), SimParams())


def test_calibrate_drive_against_the_simulator(tmp_path):
    rover = sim_rover()
    runs, cal = tmp_path / "runs.csv", tmp_path / "cal.yaml"
    answers = iter(["GO", "1.665"])  # the sim's true speed: 0.0111 m/s per % x 30 % x 5 s
    code = calibrate.main(["drive", "--speed", "30", "--seconds", "5", "--save", "--runs-csv", str(runs),
                           "--calibration-file", str(cal)],
                          input_fn=lambda prompt: next(answers), link=SimLink(rover), clock=SimClock(rover))
    assert code == 0
    assert rover.true_pose[0] == pytest.approx(10.0 + 1.665, abs=0.01)
    rows = list(csv.DictReader(runs.open()))
    assert len(rows) == 1 and float(rows[0]["rate"]) == pytest.approx(0.0111, rel=0.01)
    saved = yaml.safe_load(cal.read_text())
    assert saved["forward_mps_per_pct"] == pytest.approx(0.0111, rel=0.01)
    assert saved["forward_mps_runs"] == 1


def test_calibrate_turn_keeps_the_drive_value(tmp_path):
    runs, cal = tmp_path / "runs.csv", tmp_path / "cal.yaml"
    cal.write_text(yaml.safe_dump({"forward_mps_per_pct": 0.012}))
    for measured in ("54", "52"):
        rover = sim_rover()
        answers = iter(["GO", measured])
        assert calibrate.main(["turn", "--speed", "30", "--seconds", "3", "--save", "--runs-csv", str(runs),
                               "--calibration-file", str(cal)],
                              input_fn=lambda prompt: next(answers), link=SimLink(rover), clock=SimClock(rover)) == 0
    saved = yaml.safe_load(cal.read_text())
    assert saved["forward_mps_per_pct"] == 0.012
    assert saved["turn_dps_per_pct"] == pytest.approx((54 / 9.0 / 10 + 52 / 9.0 / 10) / 2, rel=0.01)  # 0.6 and 0.578
    assert saved["turn_dps_runs"] == 2


def test_calibrate_needs_go_and_a_matching_direction(tmp_path):
    rover = sim_rover()
    assert calibrate.main(["drive", "--runs-csv", str(tmp_path / "r.csv")], input_fn=lambda p: "no",
                          link=SimLink(rover), clock=SimClock(rover)) == 1
    assert calibrate.main(["drive", "--direction", "cw"], input_fn=lambda p: "GO",
                          link=SimLink(rover), clock=SimClock(rover)) == 2
    assert rover.true_pose == (10.0, 10.0, 0.0)  # never moved


# --- run_mission -----------------------------------------------------------------------------


def test_load_calibration(tmp_path):
    assert run_mission.load_calibration(tmp_path / "missing.yaml") == DriveCalibration()
    f = tmp_path / "cal.yaml"
    f.write_text(yaml.safe_dump({"forward_mps_per_pct": 0.0123, "turn_dps_per_pct": 0.55}))
    assert run_mission.load_calibration(f) == DriveCalibration(0.0123, 0.55)


def example_rover(params=SimParams()):
    # The example map's home is (2, 2); the robot is placed exactly there, facing north.
    return SimRover(Grid(50.0, 50.0, 0.25, True, 0.0), (2.0, 2.0, math.pi / 2), params)


def test_dry_run_end_to_end_on_the_simulator(tmp_path):
    rover = example_rover()
    answers = iter(["GO", "", ""])
    log = tmp_path / "run.jsonl"
    code = run_mission.main([str(REPO_ROOT / "maps" / "example.yaml"), "--log", str(log),
                             "--calibration", str(tmp_path / "none.yaml")],
                            input_fn=lambda prompt: next(answers), link=SimLink(rover), clock=SimClock(rover))
    assert code == 0
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    kinds = {line["kind"] for line in lines}
    assert {"setup", "operator", "event"} <= kinds
    events = [line["event"] for line in lines if line["kind"] == "event"]
    assert events.count("pick") == 2 and "end" in events


def test_quitting_at_a_pick_stops_the_rover(tmp_path):
    rover = example_rover()
    answers = iter(["GO", "q"])
    code = run_mission.main([str(REPO_ROOT / "maps" / "example.yaml"), "--log", str(tmp_path / "run.jsonl"),
                             "--calibration", str(tmp_path / "none.yaml")],
                            input_fn=lambda prompt: next(answers), link=SimLink(rover), clock=SimClock(rover))
    assert code == 130
    finals = [entry for entry in rover.log if entry[1] == "final"]
    assert finals[-1][3] == Status.DONE  # the last thing it did was the STOP, and it finished


def test_dry_run_needs_go(tmp_path):
    rover = example_rover()
    code = run_mission.main([str(REPO_ROOT / "maps" / "example.yaml"), "--log", str(tmp_path / "run.jsonl")],
                            input_fn=lambda prompt: "go", link=SimLink(rover), clock=SimClock(rover))
    assert code == 1
    assert rover.log == []
