"""Tests for sim.py (the simulated firmware + rover) and executive.py (running a mission on it).

Small maps (12 x 12 m) keep each simulated mission to well under a second of real time.
"""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from walle_planner.config import config_from_dict
from walle_planner.executive import ExecutiveSettings, Executive
from walle_planner.grid import Grid
from walle_planner.planner import plan_mission
from walle_planner.protocol import (
    AbortReason, Cmd, Command, RejectReason, Sensor, Status, command_parser, encode_command, reply_parser
)
from walle_planner.sim import SimClock, SimLink, SimParams, SimPose, SimRover
from walle_planner.simulate import NOISE, simulate
from walle_planner.world import CircleObstacle, world_from_dict

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


def small_config():
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    data["grid"].update(width_m=12.0, height_m=12.0)
    return config_from_dict(data)


def small_world(items=(("a", 3.0, 8.0), ("b", 9.0, 8.0)), obstacles=()):
    return world_from_dict({
        "frame": "local_en",
        "home": {"x_m": 6.0, "y_m": 1.5},
        "obstacles": list(obstacles),
        "items": [{"id": i, "x_m": x, "y_m": y, "weight_kg": 0.1, "radius_m": 0.04} for i, x, y in items],
    })


TREE = {"id": "tree", "type": "circle", "x_m": 6.0, "y_m": 6.0, "radius_m": 0.6}


# --- the simulated firmware ------------------------------------------------------------


class Bench:
    """A SimRover on an empty 12 x 12 m floor, driven by hand."""

    def __init__(self, **params):
        self.rover = SimRover(Grid(12.0, 12.0, 0.25, True, 0.0), (6.0, 6.0, 0.0), SimParams(**params))
        self.parser = reply_parser()

    def send(self, seq, cmd, speed=0, duration_ms=0):
        self.rover.write(encode_command(Command(seq=seq, cmd=cmd, speed=speed, duration_ms=duration_ms)))

    def run(self, seconds, heartbeat=True):
        out = []
        for _ in range(int(round(seconds / 0.1))):
            if heartbeat:
                self.send(0, Cmd.HEARTBEAT)
            self.rover.advance(0.1)
            out += self.parser.feed(self.rover.read())
        return out

    def wake(self):
        self.run(0.2)


def test_commands_are_rejected_until_the_link_is_live():
    bench = Bench()
    bench.send(1, Cmd.FORWARD, 30, 500)
    replies = bench.parser.feed(bench.rover.read())
    assert [(r.status, r.reason) for r in replies] == [(Status.REJECTED, RejectReason.NOT_AUTONOMOUS)]


def test_ack_then_done_with_elapsed_time():
    bench = Bench()
    bench.wake()
    bench.send(7, Cmd.FORWARD, 50, 1000)
    replies = bench.run(1.5)
    assert [r.status for r in replies] == [Status.ACK, Status.DONE]
    assert replies[1].seq == 7
    assert 1000 <= replies[1].elapsed_ms <= 1020  # 20 ms loop
    x, _, _ = bench.rover.true_pose
    assert x == pytest.approx(6.0 + 0.0111 * 50 * 1.0, abs=0.01)  # 0.555 m


def test_busy_is_rejected_but_stop_preempts():
    bench = Bench()
    bench.wake()
    bench.send(1, Cmd.FORWARD, 30, 3000)
    bench.run(0.5)
    bench.send(2, Cmd.ROTATE_CW, 30, 500)
    bench.send(3, Cmd.STOP, 0, 0)
    replies = [(r.seq, r.status, r.reason) for r in bench.run(0.5)]
    assert (2, Status.REJECTED, RejectReason.BUSY) in replies
    assert (1, Status.ABORTED, AbortReason.PREEMPTED) in replies
    assert (3, Status.ACK, 0) in replies and (3, Status.DONE, 0) in replies


def test_duplicate_seq_replays_the_cached_reply_without_moving_again():
    bench = Bench()
    bench.wake()
    bench.send(5, Cmd.FORWARD, 50, 400)
    bench.run(0.8)
    x_after = bench.rover.true_pose[0]
    bench.send(5, Cmd.FORWARD, 50, 400)
    replies = bench.run(0.8)
    assert [(r.seq, r.status) for r in replies] == [(5, Status.DONE)]
    assert bench.rover.true_pose[0] == x_after


def test_link_loss_aborts_and_clears_the_cache():
    # B2 fix: after the watchdog fires, a command reusing the last seq must execute, not replay.
    bench = Bench()
    bench.wake()
    bench.send(9, Cmd.FORWARD, 30, 5000)
    replies = bench.run(1.0)
    replies += bench.run(1.0, heartbeat=False)
    assert (9, Status.ABORTED, AbortReason.LINK_LOST) in [(r.seq, r.status, r.reason) for r in replies]
    bench.wake()
    bench.send(9, Cmd.FORWARD, 30, 200)
    assert [r.status for r in bench.run(0.5)] == [Status.ACK, Status.DONE]


def test_front_sensor_stops_the_rover_near_a_wall():
    bench = Bench(stop_range_m=0.3)
    bench.wake()
    bench.send(1, Cmd.FORWARD, 50, 20000)  # straight east at the x = 12 wall
    replies = bench.run(15.0)
    final = [r for r in replies if r.is_final][0]
    assert final.status == Status.STOPPED_OBSTACLE
    assert final.sensor_id in (Sensor.FRONT, Sensor.FRONT_LEFT, Sensor.FRONT_RIGHT)
    assert final.range_mm <= 300
    x, _, _ = bench.rover.true_pose
    assert 12.0 - 0.49 - 0.31 <= x <= 12.0 - 0.49  # front face stopped within 0.3 m of the wall


def test_fast_solid_check_matches_exact_geometry():
    import numpy as np
    import random
    from walle_planner.world import PolygonObstacle
    truth = Grid(12.0, 12.0, 0.25, True, 0.0, (CircleObstacle("c", 4.0, 4.0, 0.7),
                                               PolygonObstacle("p", ((7, 7), (9, 7), (9, 8.5), (7, 8.5)))))
    rover = SimRover(truth, (6.0, 6.0, 0.0), SimParams())
    rng = random.Random(0)
    xs = np.array([rng.uniform(-0.5, 12.5) for _ in range(5000)])
    ys = np.array([rng.uniform(-0.5, 12.5) for _ in range(5000)])
    np.testing.assert_array_equal(rover._solid(xs, ys), truth.clearance_at(xs, ys) <= 0)


def test_footprint_collision_and_litter_contact_are_counted():
    from walle_planner.world import Item
    truth = Grid(12.0, 12.0, 0.25, True, 0.0, (CircleObstacle("post", 8.0, 6.0, 0.3),))
    can = Item(id="can", x_m=7.0, y_m=6.0, weight_kg=0.1, radius_m=0.04)
    rover = SimRover(truth, (5.0, 6.0, 0.0), SimParams(stop_range_m=0.01), items=(can,))  # sensors effectively off
    bench = Bench()
    bench.rover = rover
    bench.wake()
    bench.send(1, Cmd.FORWARD, 30, 8000)  # 0.333 m/s east: runs over the can, then into the post
    bench.run(8.5)
    assert rover.item_contacts == 1
    assert rover.collisions == 1
    assert [entry[2] for entry in rover.collision_log] == ["can", "obstacle"]


def test_collected_items_are_not_counted():
    from walle_planner.world import Item
    truth = Grid(12.0, 12.0, 0.25, True, 0.0)
    can = Item(id="can", x_m=7.0, y_m=6.0, weight_kg=0.1, radius_m=0.04)
    rover = SimRover(truth, (5.0, 6.0, 0.0), SimParams(), items=(can,))
    rover.collect("can")
    bench = Bench()
    bench.rover = rover
    bench.wake()
    bench.send(1, Cmd.FORWARD, 30, 6000)
    bench.run(6.5)
    assert rover.item_contacts == 0


def test_rotation_directions():
    bench = Bench()
    bench.wake()
    bench.send(1, Cmd.ROTATE_CCW, 50, 1000)  # 0.6 deg/s/% x 50 % = 30 deg
    bench.run(1.5)
    assert math.degrees(bench.rover.true_pose[2]) == pytest.approx(30.0, abs=1.0)
    bench.send(2, Cmd.ROTATE_CW, 50, 2000)
    bench.run(2.5)
    assert math.degrees(bench.rover.true_pose[2]) == pytest.approx(-30.0, abs=1.0)


# --- the executive ----------------------------------------------------------------------


def test_simple_mission_picks_everything_and_stops_precisely():
    report = simulate(small_config(), small_world(obstacles=[TREE]))
    assert report.rover.collisions == 0 and report.rover.item_contacts == 0
    assert report.result.picked == list(report.plan.tour.item_ids)
    assert report.result.skipped == []
    assert report.result.returned_home
    assert all(s.in_arm_window for s in report.stops)
    for s in report.stops:
        assert abs(s.along_m) < 0.03 and abs(s.across_m) < 0.03 and abs(s.heading_deg) < 3.0


def test_closed_loop_absorbs_bad_drive_calibration():
    params = SimParams(speed_scale_error=0.10, turn_scale_error=-0.15, heading_drift_dps=1.5)
    report = simulate(small_config(), small_world(obstacles=[TREE]), params=params)
    assert len(report.result.picked) == 2
    assert all(s.in_arm_window for s in report.stops)


def test_sensor_drift_is_not_absorbed():
    # Optical flow reading 5 % long: the executive reaches where it THINKS the item is. This is I-26.
    report = simulate(small_config(), small_world(), params=SimParams(flow_scale_error=0.05))
    assert len(report.result.picked) == 2
    assert max(abs(s.along_m) + abs(s.across_m) for s in report.stops) > 0.15


def test_lost_replies_are_recovered_by_resending():
    report = simulate(small_config(), small_world(), params=SimParams(drop_reply_probability=0.15, seed=3))
    assert report.rover.replies_dropped > 0
    assert report.result.resends > 0
    assert len(report.result.picked) == 2 and report.result.returned_home


def test_hidden_obstacle_is_detoured():
    plan = plan_mission(small_config(), small_world(items=(("a", 6.0, 10.0),)))
    hidden = (CircleObstacle(id="box", x_m=6.0, y_m=6.0, radius_m=0.4),)  # right on the straight line home -> a
    report = simulate(small_config(), small_world(items=(("a", 6.0, 10.0),)), hidden=hidden)
    assert report.result.detours >= 1
    assert report.result.picked == ["a"]
    assert report.result.returned_home
    kinds = [e[1] for e in report.result.events]
    assert "unmapped_obstacle" in kinds and "back_out" in kinds
    assert plan.tour.item_ids == ("a",)


def test_item_walled_off_by_hidden_obstacles_is_skipped_and_mission_continues():
    ring = tuple(
        CircleObstacle(id=f"r{k}", x_m=3.0 + 1.6 * math.cos(a), y_m=8.0 + 1.6 * math.sin(a), radius_m=0.5)
        for k, a in enumerate([2 * math.pi * k / 8 for k in range(8)])
    )
    report = simulate(small_config(), small_world(), hidden=ring)
    assert [s[0] for s in report.result.skipped] == ["a"]
    assert report.result.picked == ["b"]
    assert report.result.returned_home


def test_one_metre_stop_range_false_stops_on_mapped_obstacles():
    # Documents I-25: a path that passes the tree at the planned clearance trips a 1.0 m ultrasonic stop.
    world = small_world(items=(("a", 6.0, 10.0),), obstacles=[{**TREE, "x_m": 6.9}])
    long_range = simulate(small_config(), world, params=SimParams(stop_range_m=1.0))
    short_range = simulate(small_config(), world, params=SimParams(stop_range_m=0.3))
    assert long_range.result.false_stops > 0
    assert short_range.result.false_stops == 0
    assert short_range.result.picked == ["a"]


def test_long_moves_are_split_into_legal_commands():
    # 1 % speed: 0.0111 m/s, so a ~6 m leg needs ~9 minutes: several commands of <= 65.535 s.
    cfg = small_config()
    world = small_world(items=(("a", 6.0, 8.0),))
    settings = ExecutiveSettings(drive_speed_pct=1, approach_speed_pct=1, turn_speed_pct=30)
    report = simulate(cfg, world, settings=settings)
    # encode_command() refuses durations over 65535 ms, so finishing at all proves the split.
    assert report.result.picked == ["a"] and report.result.returned_home
    assert report.rover.time_s > 2 * 65.535


def test_seq_discipline_and_heartbeats():
    cfg = small_config()
    world = small_world()
    plan = plan_mission(cfg, world)
    rover = SimRover(Grid(12.0, 12.0, 0.25, True, 0.0), (6.125, 1.625, math.pi / 2), SimParams(drop_reply_probability=0.1, seed=2))
    sent = []

    class RecordingLink(SimLink):
        def write(self, data):
            sent.append(bytes(data))
            super().write(data)

    executive = Executive(cfg, world, plan, RecordingLink(rover), SimClock(rover), SimPose(rover),
                          settings=ExecutiveSettings(seed=42))
    executive.run()
    commands = command_parser().feed(b"".join(sent))
    moves = [c for c in commands if c.cmd != Cmd.HEARTBEAT]
    beats = [c for c in commands if c.cmd == Cmd.HEARTBEAT]
    assert beats, "heartbeats were sent"
    previous = None
    for c in moves:
        if previous is not None and c.seq != previous.seq:
            assert c.seq == (previous.seq + 1) % 256, "a new command always takes the next seq"
        if previous is not None and c.seq == previous.seq:
            assert c == previous, "a resend repeats the exact same command"
        previous = c
    # The longest gap between any two frames stays well under the 500 ms watchdog.
    assert not any(entry[3] == Status.ABORTED for entry in rover.log)


def test_replies_for_other_seqs_are_ignored():
    # A late DONE for an older command (e.g. after a resend) must not be taken as this command's DONE:
    # the executive would send the next move while the rover is still busy, and get REJECTED/BUSY.
    from walle_planner.protocol import Reply, encode_reply

    cfg = small_config()
    world = small_world()
    plan = plan_mission(cfg, world)
    rover = SimRover(Grid(12.0, 12.0, 0.25, True, 0.0), (6.125, 1.625, math.pi / 2), SimParams())

    class StaleLink(SimLink):
        last_seq = None

        def write(self, data):
            for c in command_parser().feed(bytes(data)):
                if c.cmd != Cmd.HEARTBEAT:
                    self.last_seq = c.seq
            super().write(data)

        def read(self):
            out = super().read()
            if self.last_seq is not None:   # a stale DONE for the previous seq, every time we are read
                out = encode_reply(Reply(seq=(self.last_seq - 1) % 256, status=Status.DONE)) + out
            return out

    result = Executive(cfg, world, plan, StaleLink(rover), SimClock(rover), SimPose(rover)).run()
    assert len(result.picked) == 2 and result.returned_home
    # The closed loop would hide the bug (it keeps correcting until it gets there), so also check that the
    # stale replies cost nothing: exactly the same commands as a clean run of the same deterministic sim.
    clean_rover = SimRover(Grid(12.0, 12.0, 0.25, True, 0.0), (6.125, 1.625, math.pi / 2), SimParams())
    clean = Executive(cfg, world, plan, SimLink(clean_rover), SimClock(clean_rover), SimPose(clean_rover)).run()
    assert result.commands == clean.commands > 0
    assert rover.true_pose == pytest.approx(clean_rover.true_pose)


def test_long_leg_with_a_small_heading_error_ends_on_target():
    # Regression (Monte Carlo, Dec 29): the 3 deg "good enough" heading skipped a 1.6 deg correction, and 8.75 m
    # later the robot was 0.25 m sideways, in a blocked cell, and hit things when it turned there.
    cfg = small_config()
    world = small_world(items=())
    plan = plan_mission(cfg, world)
    rover = SimRover(Grid(12.0, 12.0, 0.25, True, 0.0), (6.125, 1.625, math.pi / 2), SimParams())
    executive = Executive(cfg, world, plan, SimLink(rover), SimClock(rover), SimPose(rover))
    executive.channel.wake()
    start = rover.true_pose[:2]
    target = (6.375, 10.375)  # 1.6 deg left of straight north, 8.75 m away
    executive._drive_to(target)
    x, y, _ = rover.true_pose
    assert math.hypot(x - target[0], y - target[1]) <= 0.04
    # What matters is the whole way there: the planner only checked clearance along the straight line,
    # so the robot must never wander off it. The old code ended up 0.25 m off before correcting.
    ux, uy = target[0] - start[0], target[1] - start[1]
    length = math.hypot(ux, uy)
    worst = max(abs((p[0] - start[0]) * uy - (p[1] - start[1]) * ux) / length for _, p, _ in rover.trace)
    assert worst <= 0.05


def test_on_pick_is_called_once_per_item_in_order():
    calls = []
    cfg = small_config()
    world = small_world()
    plan = plan_mission(cfg, world)
    rover = SimRover(Grid(12.0, 12.0, 0.25, True, 0.0), (6.125, 1.625, math.pi / 2), SimParams())
    Executive(cfg, world, plan, SimLink(rover), SimClock(rover), SimPose(rover),
              on_pick=lambda item_id, pose: calls.append(item_id)).run()
    assert calls == list(plan.tour.item_ids)


def test_realistic_noise_preset_runs_to_completion():
    report = simulate(small_config(), small_world(obstacles=[TREE]), params=replace(NOISE["realistic"], seed=4))
    assert report.result.returned_home
    assert len(report.result.picked) + len(report.result.skipped) == 2


def test_backing_out_retraces_the_track_when_straight_back_is_blocked():
    """ Monte Carlo seed 56 (Dec 29): a hidden obstacle in a corridor; straight back hits a mapped obstacle. """
    from walle_planner import montecarlo
    row = montecarlo.one_run({"seed": 56, "noise": "none", "items": (5, 17), "obstacles": (8, 15), "hidden": (0, 3),
                              "config": montecarlo.DEFAULT_CONFIG})
    assert "error" not in row
    assert row["detours"] >= 1
    assert row["picked"] == row["planned"] == 13
    assert row["home"] and row["collisions"] == 0 and row["item_contacts"] == 0
