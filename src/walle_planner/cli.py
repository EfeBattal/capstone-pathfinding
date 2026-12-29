""" Command line: plan a mission from a map file and print it.

    python -m walle_planner.cli maps/example.yaml
    python -m walle_planner.cli maps/example.yaml --no-load --plot mission.png
"""
import argparse
import dataclasses
from pathlib import Path
import sys

from walle_planner.config import ConfigError, load_config
from walle_planner.planner import PlanError, plan_mission
from walle_planner.waypoints import BackOff, Drive, FinalApproach, Pick
from walle_planner.world import MapError, load_world

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def main(argv=None) -> int :
    parser = argparse.ArgumentParser(prog = "walle_planner", description = "Plan a Mess-E litter collection mission.")
    parser.add_argument("map", type = Path, help = "litter map YAML file")
    parser.add_argument("--config", type = Path, default = DEFAULT_CONFIG, help = "planner config YAML file")
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--load", dest = "load_aware", action = "store_true", default = None,
                      help = "weight legs by the load carried (overrides the config)")
    load.add_argument("--no-load", dest = "load_aware", action = "store_false",
                      help = "plain shortest tour (overrides the config)")
    parser.add_argument("--plot", type = Path, help = "save a picture of the plan to this file (needs matplotlib)")
    parser.add_argument("--steps", action = "store_true", help = "also print every step of the route")
    args = parser.parse_args(argv)

    try :
        cfg = load_config(args.config)
        if args.load_aware is not None :
            cfg = dataclasses.replace(cfg, ordering = dataclasses.replace(cfg.ordering, load_aware = args.load_aware))
        world = load_world(args.map)
        plan = plan_mission(cfg, world)
    except (ConfigError, MapError, PlanError) as err :
        print(f"error: {err}", file = sys.stderr)
        return 2

    print(summary(plan, args.steps))
    if args.plot is not None :
        from walle_planner.plot import plot_mission
        plot_mission(cfg, world, plan, args.plot)
        print(f"plot saved to {args.plot}")
    return 0


def summary(plan, with_steps: bool = False) -> str :
    tour, route = plan.tour, plan.route
    lines = [
        f"items planned: {len(tour.item_ids)}   skipped: {len(plan.skipped)}",
        f"order ({tour.method}, load {'on' if tour.load_aware else 'off'}): "
        + (" -> ".join(("home",) + tour.item_ids + ("home",)) if tour.item_ids else "nothing to collect"),
        f"cost table distance: {tour.distance_m:.2f} m   route grid distance: {route.grid_distance_m:.2f} m   "
        f"total driven: {route.total_distance_m:.2f} m",
        "timings: " + ", ".join(f"{name} {1000 * seconds:.1f} ms" for name, seconds in plan.timings_s.items()),
    ]
    for s in plan.skipped :
        lines.append(f"skipped {s.item_id}: {s.reason} ({s.detail})")
    if with_steps :
        for step in route.steps :
            lines.append("  " + _describe(step))
    return "\n".join(lines)


def _describe(step) -> str :
    if isinstance(step, Drive) :
        target = step.to_item or "home"
        return f"drive {step.length_m:.2f} m to {target} via {len(step.points)} points"
    if isinstance(step, FinalApproach) :
        return f"face {step.item_id} (heading {step.pose.heading_rad:.3f} rad), forward {step.length_m:.2f} m"
    if isinstance(step, Pick) :
        return f"pick {step.item_id}"
    if isinstance(step, BackOff) :
        return f"back off {step.length_m:.2f} m from {step.item_id}"
    raise TypeError(f"unknown step {step!r}")


if __name__ == "__main__" :
    sys.exit(main())
