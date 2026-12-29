""" The whole global plan in one call: map + config -> order, route, skipped items, timings. """
from dataclasses import dataclass
import math
import time

from walle_planner.approach import Skipped, plan_approaches
from walle_planner.config import Config
from walle_planner.costs import CostTable, build_cost_table
from walle_planner.grid import build_grid
from walle_planner.ordering import Tour, plan_order
from walle_planner.search import GridGraph
from walle_planner.waypoints import Route, build_route
from walle_planner.world import World

UNREACHABLE = "unreachable"


class PlanError(ValueError) :
    """ Raised when no mission can be planned at all, e.g. home is blocked or off the map. """


@dataclass(frozen=True)
class MissionPlan :
    tour: Tour                       # visit order and its table cost
    route: Route                     # the moves, in order
    skipped: tuple[Skipped, ...]     # items that won't be collected, each with a reason
    table: CostTable                 # cost table of the items in the tour (home first)
    timings_s: dict[str, float]      # seconds per stage: grid, approach, costs, ordering, route, total


def plan_mission(cfg: Config, world: World) -> MissionPlan :
    """
    1. grid      obstacles grown by the inflation radius, a disk around every item
    2. approach  approach cells per item; items that can't be picked are skipped with a reason
    3. costs     distance table between home and every item, around obstacles
    4. drop      items the robot can't reach from home are skipped (reason "unreachable")
    5. order     Held-Karp or simulated annealing on the table (load-aware or not, from the config)
    6. route     real paths in that order on a fresh grid, collected items removed as it goes
    Raises PlanError if home is off the map or blocked.
    """
    timings = {}
    start = time.perf_counter()
    mark = start

    def lap(name) :
        nonlocal mark
        now = time.perf_counter()
        timings[name] = now - mark
        mark = now

    grid = build_grid(cfg, world)
    home_cell = _home_cell(grid, world)
    lap("grid")

    approaches, skipped = plan_approaches(grid, cfg, world.items)
    skipped = list(skipped)
    lap("approach")

    full_table = build_cost_table(GridGraph(grid), home_cell, approaches)
    lap("costs")

    keep = []
    for k, approach in enumerate(approaches, start=1) :
        if math.isfinite(full_table.metres[0, k]) :
            keep.append(k)
        else :
            skipped.append(Skipped(
                item_id = approach.item_id,
                reason = UNREACHABLE,
                detail = "approach cells exist, but no path from home reaches them"
            ))
    table = full_table.subset(keep)
    reachable = [approaches[k - 1] for k in keep]

    items = {item.id: item for item in world.items}
    weights = [items[a.item_id].weight_kg for a in reachable]
    tour = plan_order(table, weights, cfg)
    lap("ordering")

    route_grid = build_grid(cfg, world)
    route = build_route(
        route_grid, cfg, items,
        approaches = {a.item_id: a for a in reachable},
        order = tour.item_ids,
        home_cell = home_cell,
        distance_maps = dict(zip(table.node_ids, table.distance_maps))
    )
    lap("route")
    timings["total"] = time.perf_counter() - start

    return MissionPlan(tour = tour, route = route, skipped = tuple(skipped), table = table, timings_s = timings)


def _home_cell(grid, world: World) -> int :
    ix, iy = grid.world_to_cell(world.home.x_m, world.home.y_m)
    if not grid.in_bounds(ix, iy) :
        raise PlanError(f"home ({world.home.x_m}, {world.home.y_m}) is outside the {grid.width_m} x {grid.height_m} m map")
    if not grid.is_free(ix, iy) :
        reason = "an item" if grid.in_item_disk(*grid.cell_to_world(ix, iy)) else "an obstacle or the map edge"
        raise PlanError(
            f"home ({world.home.x_m}, {world.home.y_m}) is too close to {reason}: the robot can't turn on the spot there"
        )
    return grid.cell_id(ix, iy)
