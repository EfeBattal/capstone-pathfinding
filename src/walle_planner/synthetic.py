""" Seeded random litter maps for tests, benchmarks and the DR3 figures. Same seed, same map.

    python -m walle_planner.synthetic out.yaml --items 17 --obstacles 12 --seed 1
"""
import argparse
import math
from pathlib import Path
import random

import yaml

from walle_planner.grid import obstacle_distance
from walle_planner.world import CircleObstacle, PolygonObstacle, world_from_dict

DEFAULT_HOME = (25.0, 1.5)   # bottom-middle of the 50 x 50 m area, 1.5 m in from the edge

_HOME_CLEAR_M = 3.0          # no obstacle within this of home
_ITEM_OBSTACLE_GAP_M = 0.5   # items at least this far from obstacle surfaces (most stay collectable)
_ITEM_EDGE_GAP_M = 1.5       # and this far from the map edge
_ITEM_ITEM_GAP_M = 1.0       # and this far from each other
_MAX_TRIES = 10_000


def random_map(seed: int, items: int, obstacles: int, width_m: float = 50.0, height_m: float = 50.0,
               home: tuple[float, float] = DEFAULT_HOME) -> dict :
    """ A map dict in the docs/map_format.md layout. Raises ValueError if the area is too crowded to place everything. """
    rng = random.Random(seed)
    placed = []
    data_obstacles = []
    for k in range(obstacles) :
        for _ in range(_MAX_TRIES) :
            x = rng.uniform(2.0, width_m - 2.0)
            y = rng.uniform(2.0, height_m - 2.0)
            if rng.random() < 0.5 :
                shape = CircleObstacle(id = f"tree-{k}", x_m = round(x, 2), y_m = round(y, 2),
                                       radius_m = round(rng.uniform(0.2, 1.0), 2))
                entry = {"id": shape.id, "type": "circle", "x_m": shape.x_m, "y_m": shape.y_m, "radius_m": shape.radius_m}
            else :
                w, h = rng.uniform(1.0, 4.0), rng.uniform(0.5, 2.0)
                if rng.random() < 0.5 :
                    w, h = h, w
                corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
                corners = tuple((round(px, 2), round(py, 2)) for px, py in corners)
                shape = PolygonObstacle(id = f"bench-{k}", points_m = corners)
                entry = {"id": shape.id, "type": "polygon", "points_m": [list(p) for p in corners]}
            if float(obstacle_distance(shape, home[0], home[1])) >= _HOME_CLEAR_M :
                placed.append(shape)
                data_obstacles.append(entry)
                break
        else :
            raise ValueError(f"could not place obstacle {k} after {_MAX_TRIES} tries")

    data_items = []
    spots = []
    for k in range(items) :
        for _ in range(_MAX_TRIES) :
            x = round(rng.uniform(_ITEM_EDGE_GAP_M, width_m - _ITEM_EDGE_GAP_M), 2)
            y = round(rng.uniform(_ITEM_EDGE_GAP_M, height_m - _ITEM_EDGE_GAP_M), 2)
            if any(float(obstacle_distance(o, x, y)) < _ITEM_OBSTACLE_GAP_M for o in placed) :
                continue
            if any(math.dist((x, y), s) < _ITEM_ITEM_GAP_M for s in spots) :
                continue
            if math.dist((x, y), home) < _HOME_CLEAR_M :
                continue
            spots.append((x, y))
            data_items.append({
                "id": f"item-{k}",
                "x_m": x,
                "y_m": y,
                "weight_kg": round(rng.uniform(0.01, 0.5), 3),
                "radius_m": round(rng.uniform(0.02, 0.06), 3),
            })
            break
        else :
            raise ValueError(f"could not place item {k} after {_MAX_TRIES} tries")

    data = {
        "frame": "local_en",
        "home": {"x_m": home[0], "y_m": home[1]},
        "obstacles": data_obstacles,
        "items": data_items,
    }
    world_from_dict(data)   # never hand out a map our own loader would reject
    return data


def main(argv=None) -> int :
    parser = argparse.ArgumentParser(prog = "walle_planner.synthetic", description = "Write a seeded random litter map.")
    parser.add_argument("out", type = Path)
    parser.add_argument("--items", type = int, default = 17)
    parser.add_argument("--obstacles", type = int, default = 12)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args(argv)
    data = random_map(args.seed, args.items, args.obstacles)
    header = f"# Synthetic map: seed {args.seed}, {args.items} items, {args.obstacles} obstacles (walle_planner.synthetic)\n"
    args.out.write_text(header + yaml.safe_dump(data, sort_keys = False), encoding = "utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__" :
    raise SystemExit(main())
