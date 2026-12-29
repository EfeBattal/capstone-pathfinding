""" Timing benchmark for the requirements: run on the TX2 to get the numbers for DR3.

    python -m walle_planner.benchmark                 # print a table
    python -m walle_planner.benchmark --json out.json # also save the raw numbers

PP-1  global plan time         plan_mission() on maps of 2-50 items           target <= 5 s
PP-2  replan time              add an obstacle, rebuild the graph, new path   target <= 200 ms
PP-3  exact ordering limit     Held-Karp time at the configured item limit    must fit inside PP-1
"""
import argparse
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
import time

import numba
import numpy as np
import scipy

from walle_planner.config import load_config
from walle_planner.grid import build_grid
from walle_planner.ordering import held_karp, simulated_annealing
from walle_planner.planner import plan_mission
from walle_planner.search import GridGraph, find_path
from walle_planner.synthetic import random_map
from walle_planner.waypoints import Drive
from walle_planner.world import load_world, world_from_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
EXAMPLE_MAP = REPO_ROOT / "maps" / "example.yaml"

ITEM_COUNTS = (10, 17, 18, 30, 50)
REPEATS = 3
REPLANS = 20
UNMAPPED_DISK_M = 1.27   # max unmapped obstacle (1.0 m) + ultrasonic cone uncertainty (0.27 m), Dec 4 design


def main(argv=None) -> int :
    parser = argparse.ArgumentParser(prog = "walle_planner.benchmark")
    parser.add_argument("--config", type = Path, default = DEFAULT_CONFIG)
    parser.add_argument("--json", type = Path, help = "also write the raw numbers to this file")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    results = {
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "config": str(args.config),
    }
    print(f"Python {results['python']} on {results['machine']} | numpy {results['numpy']} scipy {results['scipy']} numba {results['numba']}")

    # numba: first call compiles (or loads the on-disk cache); every later call is fast.
    t = time.perf_counter()
    metres, weights = _instance(4, 0)
    held_karp(metres, weights, 50.0, True)
    simulated_annealing(metres, weights, 50.0, True, iterations = 10, restarts = 1, seed = 0, final_temp_ratio = 0.001)
    results["numba_first_call_s"] = time.perf_counter() - t
    print(f"numba first call (compile or cache load): {results['numba_first_call_s']:.2f} s\n")

    print("PP-1 global plan (median / max of 3), target <= 5 s")
    print(f"{'items':>5} {'method':<20} {'grid':>7} {'approach':>9} {'costs':>7} {'order':>7} {'route':>7} {'total':>7}  skipped")
    results["pp1"] = []
    maps = [("example", load_world(EXAMPLE_MAP))]
    maps += [(f"random n={n}", world_from_dict(random_map(seed = n, items = n, obstacles = 12))) for n in ITEM_COUNTS]
    for name, world in maps :
        runs = [plan_mission(cfg, world) for _ in range(REPEATS)]
        stage = {k: statistics.median(r.timings_s[k] for r in runs) for k in runs[0].timings_s}
        worst = max(r.timings_s["total"] for r in runs)
        plan = runs[0]
        row = {
            "map": name,
            "items": len(world.items),
            "planned": len(plan.tour.item_ids),
            "skipped": len(plan.skipped),
            "method": plan.tour.method,
            "median_s": stage,
            "max_total_s": worst,
            "table_distance_m": plan.tour.distance_m,
            "route_grid_distance_m": plan.route.grid_distance_m,
            "total_distance_m": plan.route.total_distance_m,
        }
        results["pp1"].append(row)
        print(f"{len(world.items):>5} {plan.tour.method:<20} " + " ".join(
            f"{1000 * stage[k]:>{w}.0f}" for k, w in (("grid", 7), ("approach", 9), ("costs", 7), ("ordering", 7), ("route", 7))
        ) + f" {stage['total']:>6.2f}s  {len(plan.skipped)}   (max {worst:.2f} s)")

    print("\nPP-2 replan after an unmapped obstacle (ms), target <= 200 ms")
    results["pp2"] = _replan_benchmark(cfg)
    r = results["pp2"]
    print(f"  add disk:      median {r['add_disk_ms']['median']:.1f}   max {r['add_disk_ms']['max']:.1f}")
    print(f"  rebuild graph: median {r['graph_ms']['median']:.1f}   max {r['graph_ms']['max']:.1f}")
    print(f"  new path:      median {r['path_ms']['median']:.1f}   max {r['path_ms']['max']:.1f}")
    print(f"  total:         median {r['total_ms']['median']:.1f}   max {r['total_ms']['max']:.1f}   ({r['replans']} replans, {r['no_path']} with no path)")

    print(f"\nPP-3 Held-Karp at the limit ({cfg.ordering.exact_max_items} items) and one above (ordering stage only)")
    results["pp3"] = []
    for n in (cfg.ordering.exact_max_items, cfg.ordering.exact_max_items + 1) :
        metres, weights = _instance(n, n)
        t = time.perf_counter()
        held_karp(metres, weights, 50.0, True)
        seconds = time.perf_counter() - t
        results["pp3"].append({"items": n, "held_karp_s": seconds, "dp_table_mb": (1 << n) * n * 9 / 1e6})
        print(f"  n = {n}: {seconds:.3f} s, DP tables {(1 << n) * n * 9 / 1e6:.1f} MB")

    if args.json is not None :
        args.json.write_text(json.dumps(results, indent = 2), encoding = "utf-8")
        print(f"\nraw numbers written to {args.json}")
    return 0


def _replan_benchmark(cfg) -> dict :
    """
    On a 17-item map: pick points on the planned route, pretend the sensor saw something there, and time what
    the executive will do: block a disk, rebuild the graph, find a path from a free cell before the point to the
    route's end beyond it. The robot-starts-inside-the-disk case (Dec 29 finding) is avoided by starting the
    replan from a free cell further back, as the back-up manoeuvre will.
    """
    world = world_from_dict(random_map(seed = 17, items = 17, obstacles = 12))
    plan = plan_mission(cfg, world)
    drives = [s for s in plan.route.steps if isinstance(s, Drive) and s.length_m > 6.0]
    rng = random.Random(0)
    add, graph_t, path_t, total, no_path = [], [], [], [], 0
    for k in range(REPLANS) :
        grid = build_grid(cfg, world)
        GridGraph(grid)
        drive = drives[k % len(drives)]
        a, b = drive.points[0], drive.points[-1]
        f = rng.uniform(0.4, 0.6)
        px, py = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
        back = 2.5 / math.dist(a, b)   # replan from 2.5 m before the detection point
        sx, sy = a[0] + (b[0] - a[0]) * (f - back), a[1] + (b[1] - a[1]) * (f - back)
        t0 = time.perf_counter()
        grid.add_blocked_disk(px, py, UNMAPPED_DISK_M, f"unmapped-{k}")
        t1 = time.perf_counter()
        graph = GridGraph(grid)
        t2 = time.perf_counter()
        start = grid.cell_id(*grid.world_to_cell(sx, sy))
        goal = grid.cell_id(*grid.world_to_cell(*b))
        if grid.free.flat[start] and grid.free.flat[goal] :
            if find_path(graph, start, [goal]) is None :
                no_path += 1
        else :
            no_path += 1
        t3 = time.perf_counter()
        add.append(1000 * (t1 - t0))
        graph_t.append(1000 * (t2 - t1))
        path_t.append(1000 * (t3 - t2))
        total.append(1000 * (t3 - t0))
    stats = lambda xs : {"median": statistics.median(xs), "max": max(xs)}
    return {"replans": REPLANS, "no_path": no_path, "add_disk_ms": stats(add), "graph_ms": stats(graph_t),
            "path_ms": stats(path_t), "total_ms": stats(total)}


def _instance(n: int, seed: int) :
    rng = random.Random(seed)
    points = [(rng.uniform(0, 50), rng.uniform(0, 50)) for _ in range(n + 1)]
    metres = np.array([[math.dist(a, b) for b in points] for a in points])
    return metres, np.array([rng.uniform(0.0, 0.5) for _ in range(n)])


if __name__ == "__main__" :
    raise SystemExit(main())
