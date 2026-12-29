""" Many simulated missions on random maps: the evidence for PP-4 (no collisions) and PP-5 (collection rate).

    python -m walle_planner.montecarlo --runs 1000 --noise none --out out_tmp/mc_none.jsonl
    python -m walle_planner.montecarlo --runs 200 --noise realistic --workers 4

Each run: a random map (5-17 items, 8-15 obstacles), 0-3 hidden obstacles (at most 1.0 m across, half of them dropped
on the planned route so detours really happen), the noise preset, a full executive run, and the collision check.
One JSON line per run; the summary at the end is what goes into the DR3 report.
"""
import argparse
from dataclasses import asdict, replace
import json
import math
from multiprocessing import Pool
from pathlib import Path
import random
import sys
import time

from walle_planner.config import load_config
from walle_planner.executive import ExecutiveError
from walle_planner.planner import PlanError, plan_mission
from walle_planner.simulate import NOISE, simulate
from walle_planner.synthetic import random_map
from walle_planner.waypoints import Drive
from walle_planner.world import CircleObstacle, world_from_dict

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
_HIDDEN_CLEAR_OF_ITEMS_M = 1.5    # don't drop a hidden obstacle right on an item or home: that's a different test
_HIDDEN_RADIUS_M = (0.2, 0.5)     # at most 1.0 m across: the unmapped-obstacle assumption


def one_run(job: dict) -> dict :
    seed = job["seed"]
    rng = random.Random(seed)
    cfg = load_config(job["config"])
    n_items = rng.randint(*job["items"])
    world = world_from_dict(random_map(seed = seed, items = n_items, obstacles = rng.randint(*job["obstacles"])))
    record = {"seed": seed, "items": n_items, "noise": job["noise"]}
    try :
        plan = plan_mission(cfg, world)
    except PlanError as err :
        return {**record, "error": f"plan: {err}"}
    hidden = _hidden_obstacles(rng, rng.randint(*job["hidden"]), plan, world, cfg)
    params = replace(NOISE[job["noise"]], seed = seed)
    start = time.perf_counter()
    try :
        report = simulate(cfg, world, params = params, hidden = hidden)
    except ExecutiveError as err :
        return {**record, "hidden": len(hidden), "error": f"executive: {err}"}
    r, rover = report.result, report.rover
    errors = [math.hypot(s.along_m, s.across_m) for s in report.stops]
    return {
        **record,
        "hidden": len(hidden),
        "planned": len(plan.tour.item_ids),
        "skipped_by_planner": [s.reason for s in plan.skipped],
        "picked": len(r.picked),
        "skipped_by_executive": [reason for _, reason in r.skipped],
        "home": r.returned_home,
        "collisions": rover.collisions,
        "item_contacts": rover.item_contacts,
        "collision_log": [(t, [round(v, 3) for v in pose], what) for t, pose, what in rover.collision_log],
        "in_arm_window": sum(s.in_arm_window for s in report.stops),
        "max_stop_error_m": max(errors) if errors else 0.0,
        "detours": r.detours,
        "false_stops": r.false_stops,
        "untracked_back_outs": sum(1 for _, kind, _ in r.events if kind == "back_out_untracked"),
        "resends": r.resends,
        "mission_min": rover.time_s / 60,
        "driven_m": rover.true_distance_m,
        "plan_s": report.plan.timings_s["total"],
        "wall_s": time.perf_counter() - start,
    }


def _hidden_obstacles(rng: random.Random, count: int, plan, world, cfg) -> tuple :
    """ Half on the planned route (mid-leg), half anywhere; never within 1.5 m of an item or home. """
    legs = [s for s in plan.route.steps if isinstance(s, Drive) and len(s.points) >= 2 and s.length_m > 4.0]
    keep_clear = [(i.x_m, i.y_m) for i in world.items] + [(world.home.x_m, world.home.y_m)]
    hidden = []
    for k in range(count) :
        for _ in range(200) :
            if legs and rng.random() < 0.5 :
                leg = rng.choice(legs)
                j = rng.randrange(len(leg.points) - 1)
                (ax, ay), (bx, by) = leg.points[j], leg.points[j + 1]
                f = rng.uniform(0.3, 0.7)
                x, y = ax + (bx - ax) * f, ay + (by - ay) * f
            else :
                x, y = rng.uniform(2, cfg.grid.width_m - 2), rng.uniform(2, cfg.grid.height_m - 2)
            if all(math.dist((x, y), p) >= _HIDDEN_CLEAR_OF_ITEMS_M for p in keep_clear) :
                hidden.append(CircleObstacle(id = f"hidden-{k}", x_m = x, y_m = y, radius_m = rng.uniform(*_HIDDEN_RADIUS_M)))
                break
    return tuple(hidden)


def summarize(rows: list) -> str :
    ok = [r for r in rows if "error" not in r]
    failed = [r for r in rows if "error" in r]
    total_items = sum(r["items"] for r in ok)
    planned = sum(r["planned"] for r in ok)
    picked = sum(r["picked"] for r in ok)
    collisions = sum(r["collisions"] for r in ok)
    contacts = sum(r["item_contacts"] for r in ok)
    window = sum(r["in_arm_window"] for r in ok)
    planner_skips, executive_skips = {}, {}
    for r in ok :
        for reason in r["skipped_by_planner"] :
            planner_skips[reason] = planner_skips.get(reason, 0) + 1
        for reason in r["skipped_by_executive"] :
            executive_skips[reason] = executive_skips.get(reason, 0) + 1
    runs_with_collision = sum(r["collisions"] > 0 for r in ok)
    lines = [
        f"runs: {len(rows)} ({len(failed)} failed)   noise: {rows[0]['noise'] if rows else '-'}",
        f"PP-4 collisions with obstacles/walls: {collisions} in {runs_with_collision} runs"
        f"   (ran over uncollected litter: {contacts})",
        f"PP-5 collected: {picked}/{planned} planned items ({100 * picked / max(planned, 1):.1f} %),"
        f" {picked}/{total_items} of all items ({100 * picked / max(total_items, 1):.1f} %)",
        f"stops inside the arm window: {window}/{picked} ({100 * window / max(picked, 1):.1f} %)",
        f"skipped by the planner: {planner_skips or 'none'}",
        f"skipped by the executive: {executive_skips or 'none'}",
        f"returned home: {sum(r['home'] for r in ok)}/{len(ok)}   detours: {sum(r['detours'] for r in ok)}"
        f"   untracked back-outs: {sum(r.get('untracked_back_outs', 0) for r in ok)}"
        f"   false stops: {sum(r['false_stops'] for r in ok)}",
    ]
    if ok :
        times = sorted(r["mission_min"] for r in ok)
        lines.append(f"mission time: median {times[len(times) // 2]:.1f} min, max {times[-1]:.1f} min")
    for r in failed[:10] :
        lines.append(f"FAILED seed {r['seed']}: {r['error']}")
    return "\n".join(lines)


def main(argv=None) -> int :
    parser = argparse.ArgumentParser(prog = "walle_planner.montecarlo")
    parser.add_argument("--runs", type = int, default = 100)
    parser.add_argument("--first-seed", type = int, default = 1)
    parser.add_argument("--noise", choices = sorted(NOISE), default = "none")
    parser.add_argument("--items", default = "5-17")
    parser.add_argument("--obstacles", default = "8-15")
    parser.add_argument("--hidden", default = "0-3")
    parser.add_argument("--workers", type = int, default = 4)
    parser.add_argument("--config", default = str(DEFAULT_CONFIG))
    parser.add_argument("--out", type = Path, default = None)
    parser.add_argument("--summarize", type = Path, nargs = "+", help = "only summarize these JSON-lines files")
    args = parser.parse_args(argv)
    if args.summarize :
        rows = [json.loads(line) for path in args.summarize for line in path.read_text(encoding = "utf-8").splitlines() if line]
        print(summarize(sorted(rows, key = lambda r : r["seed"])))
        return 0
    span = lambda text : tuple(int(v) for v in text.split("-")) if "-" in text else (int(text), int(text))
    jobs = [{"seed": s, "noise": args.noise, "items": span(args.items), "obstacles": span(args.obstacles),
             "hidden": span(args.hidden), "config": args.config}
            for s in range(args.first_seed, args.first_seed + args.runs)]
    out = args.out.open("w", encoding = "utf-8") if args.out else None
    rows = []
    with Pool(args.workers) as pool :
        for k, row in enumerate(pool.imap_unordered(one_run, jobs), start = 1) :
            rows.append(row)
            if out :
                out.write(json.dumps(row) + "\n")
                out.flush()
            if k % 50 == 0 :
                print(f"{k}/{len(jobs)} done", file = sys.stderr, flush = True)
    if out :
        out.close()
    print(summarize(sorted(rows, key = lambda r : r["seed"])))
    return 0


if __name__ == "__main__" :
    sys.exit(main())
