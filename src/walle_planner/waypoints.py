""" Route: the visit order turned into the moves the robot actually makes.

For each item in order:
  1. Drive      grid path from the current cell to the item's cheapest approach cell, smoothed into straight segments
  2. Approach   turn to face the item, drive straight to the exact pick pose (approach.py)
  3. Pick       the arm's job
  4. Back off   reverse straight to the approach cell (just driven, so known to be clear)
  then the item's disk is removed (it's collected) and the next leg starts from that cell.
Finally drive home.
"""
from dataclasses import dataclass
import math
import numpy as np

from walle_planner.approach import Approach, PickPose, pick_pose
from walle_planner.config import Config
from walle_planner.grid import Grid
from walle_planner.search import GridGraph, distances_from, find_path, reconstruct
from walle_planner.world import Item

_SEGMENT_SAMPLE_FRACTION = 0.25   # check straight segments every quarter cell
_HOME = "home"                     # same id as costs.HOME (not imported: costs.py doesn't need to know about routes)

Point = tuple[float, float]


class RouteError(RuntimeError) :
    """ Raised when a leg that the cost table said was reachable has no path. That means a bug, not a bad map. """


@dataclass(frozen=True)
class Drive :
    points: tuple[Point, ...]   # robot centre, start first; turn on the spot at every point
    length_m: float
    to_item: str | None         # the item this leg drives toward, None for the leg home


@dataclass(frozen=True)
class FinalApproach :
    item_id: str
    start: Point                # the approach cell centre
    pose: PickPose              # where to stop, and the heading to face (turn first, then drive straight)
    length_m: float


@dataclass(frozen=True)
class Pick :
    item_id: str


@dataclass(frozen=True)
class BackOff :
    item_id: str
    end: Point                  # back at the approach cell centre, still facing the item
    length_m: float


Step = Drive | FinalApproach | Pick | BackOff


@dataclass(frozen=True)
class Route :
    steps: tuple[Step, ...]
    grid_distance_m: float      # Drive steps only: comparable with the cost table
    total_distance_m: float     # everything the robot drives, approaches and back-offs included


def build_route(grid: Grid, cfg: Config, items: dict[str, Item], approaches: dict[str, Approach],
                order: tuple[str, ...], home_cell: int, distance_maps: dict[str, np.ndarray] | None = None) -> Route :
    """
    Walk the order with real searches. grid is CHANGED: each item's disk is removed once it is collected,
    so pass a fresh grid from build_grid(), not one you still need.

    Which approach cell each leg ends at:
      without distance_maps: the one closest to where the robot is
      with distance_maps (node id -> grid distance from that node to every cell, "home" included, as in
      CostTable.distance_maps): the one with the least (distance from here) + (distance to the NEXT stop),
      so the robot doesn't stop on the far side of an item from where it goes next.
    Raises RouteError if a leg has no path (the cost table said it had one).
    """
    steps = []
    grid_distance = 0.0
    total_distance = 0.0
    here = home_cell
    graph = GridGraph(grid)

    for k, item_id in enumerate(order) :
        item = items[item_id]
        next_id = order[k + 1] if k + 1 < len(order) else _HOME
        next_map = distance_maps[next_id] if distance_maps is not None else None
        path_cells, goal = _leg(graph, here, approaches[item_id].cells, next_map)
        if path_cells is None :
            raise RouteError(f"no path from cell {grid.cell_from_id(here)} to any approach cell of {item_id!r}")
        drive = _drive_step(grid, path_cells, item_id)
        pose = pick_pose(grid, cfg, goal, item)
        start = grid.cell_to_world(*grid.cell_from_id(goal))
        move = math.hypot(pose.x_m - start[0], pose.y_m - start[1])
        steps += [
            drive,
            FinalApproach(item_id = item_id, start = start, pose = pose, length_m = move),
            Pick(item_id = item_id),
            BackOff(item_id = item_id, end = start, length_m = move)
        ]
        grid_distance += drive.length_m
        total_distance += drive.length_m + 2 * move

        if item_id in grid.item_disks :
            grid.remove_item_disk(item_id)
            graph = GridGraph(grid)
        here = goal

    path = find_path(graph, here, [home_cell])
    if path is None :
        raise RouteError(f"no path from cell {grid.cell_from_id(here)} back home")
    drive = _drive_step(grid, path.cells, None)
    steps.append(drive)
    grid_distance += drive.length_m
    total_distance += drive.length_m
    return Route(steps = tuple(steps), grid_distance_m = grid_distance, total_distance_m = total_distance)


def _leg(graph: GridGraph, here: int, goals: tuple[int, ...], next_map) -> tuple[tuple[int, ...] | None, int | None] :
    """ Cells of the path from here to the chosen goal, and the goal. (None, None) if no goal is reachable. """
    if next_map is None :
        path = find_path(graph, here, goals)
        return (None, None) if path is None else (path.cells, path.goal)
    distance_m, predecessor, _ = distances_from(graph, [here])
    goals = np.asarray(goals, dtype=np.int64)
    reach = distance_m[goals]
    if not np.any(np.isfinite(reach)) :
        return (None, None)
    score = reach + next_map[goals]   # inf where this leg or the next one can't be driven from that cell
    if not np.any(np.isfinite(score)) :
        score = reach                  # next stop unknown from every candidate: judge on this leg alone
    goal = int(goals[int(np.argmin(score))])   # goals are sorted, so ties go to the lowest cell id
    return (reconstruct(predecessor, goal), goal)


def smooth(grid: Grid, points: list[Point]) -> list[Point] :
    """
    Drop corner points where a straight line can replace them. From each kept point, extend to the next points
    one by one and stop at the first one that can't be reached in a straight, clear line.
    A step to the very next point is always allowed (it is a grid move the search already accepted).
    Never longer than the input: a straight line is never longer than the path it replaces.
    """
    if len(points) <= 2 :
        return list(points)
    kept = [points[0]]
    i = 0
    while i < len(points) - 1 :
        j = i + 1
        while j + 1 < len(points) and segment_is_clear(grid, points[i], points[j + 1]) :
            j += 1
        kept.append(points[j])
        i = j
    return kept


def segment_is_clear(grid: Grid, a: Point, b: Point) -> bool :
    """
    True if the robot centre can move straight from a to b: clear of obstacles (with inflation) and of every item disk.
    Samples in cells far from everything are accepted by a mask lookup (grid.surely_free_at); only the rest get the
    exact geometry check. Same answer as checking every sample exactly, about 10x faster on open floor.
    """
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    samples = max(2, math.ceil(length / (_SEGMENT_SAMPLE_FRACTION * grid.cell_m)) + 1)
    t = np.linspace(0.0, 1.0, samples)
    xs = a[0] + (b[0] - a[0]) * t
    ys = a[1] + (b[1] - a[1]) * t
    unsure = ~grid.surely_free_at(xs, ys)
    if not unsure.any() :
        return True
    xs, ys = xs[unsure], ys[unsure]
    if np.any(grid.clearance_at(xs, ys) < grid.inflation_radius_m) :
        return False
    return not np.any(grid.in_item_disk(xs, ys))


def polyline_length(points) -> float :
    return (sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])))


def _drive_step(grid: Grid, cells: tuple[int, ...], to_item: str | None) -> Drive :
    points = [grid.cell_to_world(*grid.cell_from_id(c)) for c in cells]
    points = smooth(grid, points)
    return Drive(points = tuple(points), length_m = polyline_length(points), to_item = to_item)
