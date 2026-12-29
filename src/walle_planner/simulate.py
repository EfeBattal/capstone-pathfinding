""" Run a whole mission in simulation: plan, execute on the simulated STM32 + rover, report how well each stop went.

    python -m walle_planner.simulate maps/example.yaml
    python -m walle_planner.simulate maps/atrium.yaml --noise realistic --hidden 12,20,0.4 --plot sim.png

Stop quality is measured against the arm v4 window (+-0.08 m along the line to the item, +-0.06 m across it,
+-5 deg heading) using the TRUE pose, which on the real robot is what the tape measure gives you.
"""
import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
import sys

from walle_planner.approach import pick_distance
from walle_planner.config import ConfigError, load_config
from walle_planner.executive import DriveCalibration, Executive, ExecutiveError, ExecutiveSettings, MissionResult
from walle_planner.grid import Grid
from walle_planner.planner import MissionPlan, PlanError, plan_mission
from walle_planner.sim import SimClock, SimLink, SimParams, SimPose, SimRover
from walle_planner.world import CircleObstacle, MapError, World, load_world

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"

# ASSUMED error sizes until the floor calibration and the optical flow + IMU tests give real ones.
NOISE = {
    "none": SimParams(),
    "good": SimParams(                # what decent sensors might do: still ASSUMED, replace with measured values
        speed_scale_error = 0.05,
        turn_scale_error = -0.08,
        heading_drift_dps = 1.0,
        flow_scale_error = 0.005,     # flow calibrated to 0.5 %
        flow_noise = 0.005,
        imu_drift_dps = 0.02,
        drop_reply_probability = 0.01,
    ),
    "realistic": SimParams(
        speed_scale_error = 0.05,     # calibration 5 % off
        turn_scale_error = -0.08,     # turns 8 % short
        heading_drift_dps = 1.0,      # tracks not perfectly matched
        flow_scale_error = 0.02,      # optical flow reads 2 % long
        flow_noise = 0.02,
        imu_drift_dps = 0.2,
        drop_reply_probability = 0.01,
    ),
}

ARM_ALONG_M = 0.08
ARM_ACROSS_M = 0.06
ARM_HEADING_DEG = 5.0


@dataclass(frozen=True)
class StopError :
    item_id: str
    along_m: float        # true distance to the item minus the pick distance (+ = stopped short)
    across_m: float       # sideways offset of the item from the robot's heading line
    heading_deg: float    # how far the robot points away from the item

    @property
    def in_arm_window(self) -> bool :
        return (abs(self.along_m) <= ARM_ALONG_M and abs(self.across_m) <= ARM_ACROSS_M
                and abs(self.heading_deg) <= ARM_HEADING_DEG)


@dataclass
class SimReport :
    plan: MissionPlan
    result: MissionResult
    stops: list
    rover: SimRover


def simulate(cfg, world: World, *, params: SimParams = SimParams(), hidden: tuple = (),
             start_heading_rad: float = math.pi / 2, settings: ExecutiveSettings = ExecutiveSettings(),
             calibration: DriveCalibration = DriveCalibration()) -> SimReport :
    """ Plan on the map, then execute on a rover whose world also contains the hidden obstacles. """
    plan = plan_mission(cfg, world)
    truth = Grid(cfg.grid.width_m, cfg.grid.height_m, cfg.grid.cell_m, cfg.grid.boundary_is_obstacle, 0.0,
                 tuple(world.obstacles) + tuple(hidden))
    home_cell = plan.table.cells[0][0]
    hx, hy = truth.cell_to_world(*truth.cell_from_id(home_cell))
    rover = SimRover(truth, (hx, hy, start_heading_rad), params, items = world.items)
    items = {item.id: item for item in world.items}
    stops = []

    def on_pick(item_id, _estimated) :
        rover.collect(item_id)
        x, y, h = rover.true_pose
        item = items[item_id]
        distance = math.hypot(item.x_m - x, item.y_m - y)
        bearing = math.atan2(item.y_m - y, item.x_m - x)
        off = (bearing - h + math.pi) % (2 * math.pi) - math.pi
        stops.append(StopError(
            item_id = item_id,
            along_m = distance * math.cos(off) - pick_distance(cfg),
            across_m = distance * math.sin(off),
            heading_deg = math.degrees(off)
        ))

    executive = Executive(cfg, world, plan, SimLink(rover), SimClock(rover), SimPose(rover),
                          calibration = calibration, settings = settings, on_pick = on_pick)
    result = executive.run()
    return SimReport(plan = plan, result = result, stops = stops, rover = rover)


def main(argv=None) -> int :
    parser = argparse.ArgumentParser(prog = "walle_planner.simulate", description = "Simulate a Mess-E mission.")
    parser.add_argument("map", type = Path)
    parser.add_argument("--config", type = Path, default = DEFAULT_CONFIG)
    parser.add_argument("--noise", choices = sorted(NOISE), default = "none")
    parser.add_argument("--seed", type = int, default = 0)
    parser.add_argument("--stop-range", type = float, default = None, help = "ultrasonic stop distance in m (default 0.3)")
    parser.add_argument("--hidden", action = "append", default = [], metavar = "X,Y,R",
                        help = "an obstacle the map doesn't show (repeat for more)")
    parser.add_argument("--plot", type = Path)
    args = parser.parse_args(argv)
    try :
        cfg = load_config(args.config)
        world = load_world(args.map)
        hidden = tuple(
            CircleObstacle(id = f"hidden-{k}", x_m = float(x), y_m = float(y), radius_m = float(r))
            for k, (x, y, r) in enumerate(h.split(",") for h in args.hidden)
        )
        params = replace(NOISE[args.noise], seed = args.seed)
        if args.stop_range is not None :
            params = replace(params, stop_range_m = args.stop_range)
        report = simulate(cfg, world, params = params, hidden = hidden)
    except (ConfigError, MapError, PlanError, ExecutiveError, ValueError) as err :
        print(f"error: {err}", file = sys.stderr)
        return 2
    print(summary(report))
    if args.plot is not None :
        from walle_planner.plot import plot_simulation
        plot_simulation(cfg, world, report, hidden, args.plot)
        print(f"plot saved to {args.plot}")
    return 0


def summary(report: SimReport) -> str :
    r, rover = report.result, report.rover
    lines = [
        f"picked {len(r.picked)}/{len(report.plan.tour.item_ids)}   skipped {len(r.skipped)}   "
        f"home {'yes' if r.returned_home else 'NO'}   mission time {rover.time_s / 60:.1f} min   driven {rover.true_distance_m:.1f} m",
        f"commands {r.commands}   resends {r.resends} (replies lost on the wire: {rover.replies_dropped})   "
        f"detours {r.detours}   false stops {r.false_stops}",
        f"collisions with obstacles/walls {rover.collisions}   ran over uncollected litter {rover.item_contacts}",
    ]
    if report.stops :
        ok = sum(s.in_arm_window for s in report.stops)
        worst = max(report.stops, key = lambda s : max(abs(s.along_m) / ARM_ALONG_M, abs(s.across_m) / ARM_ACROSS_M,
                                                     abs(s.heading_deg) / ARM_HEADING_DEG))
        lines.append(f"stops inside the arm window: {ok}/{len(report.stops)}   worst: {worst.item_id} "
                     f"along {worst.along_m:+.3f} m, across {worst.across_m:+.3f} m, heading {worst.heading_deg:+.1f} deg")
    x, y, _ = rover.true_pose
    ex, ey, _ = rover.estimated_pose
    lines.append(f"end: pose estimate is {math.hypot(x - ex, y - ey):.2f} m from the true position")
    for item_id, reason in r.skipped :
        lines.append(f"skipped {item_id}: {reason}")
    return "\n".join(lines)


if __name__ == "__main__" :
    sys.exit(main())
