""" Approach cells: where the robot can end its grid path so the arm can pick up an item.

Two-stage approach (decided Dec 29, after the arm v4 tolerance numbers):
  1. The grid path ends at an approach cell near the item. The robot turns on the spot to face the item.
  2. A short straight final move toward the item stops the robot with the item at exactly the arm's
     nominal reach (robot centre 0.64 m from the item with the default config).
Stopping at a cell centre is not enough on its own: a 0.25 m cell is up to 0.125 m off the exact
pick distance, and the arm only tolerates +-0.08 m of stopping error.
"""
from dataclasses import dataclass
import math
import numpy as np

from walle_planner.config import Config
from walle_planner.grid import Grid, item_disk_radius
from walle_planner.world import Item

# Reasons an item is skipped. The planner reports these instead of failing the whole mission.
OUTSIDE_MAP = "outside_map"
TOO_HEAVY = "too_heavy"
TOO_BIG = "too_big"
INSIDE_OBSTACLE = "inside_obstacle"
NO_APPROACH_CELL = "no_approach_cell"

_MOVE_SAMPLE_FRACTION = 0.25   # check the final move every quarter cell


@dataclass(frozen=True)
class Approach :
    item_id: str
    cells: tuple[int, ...]   # flat cell ids, sorted; never empty


@dataclass(frozen=True)
class Skipped :
    item_id: str
    reason: str    # one of the constants above (or a later module's own)
    detail: str    # human-readable, with the numbers that caused it


@dataclass(frozen=True)
class PickPose :
    """ Where the robot centre stops for the pick, and which way it faces (rad, 0 = east, counter-clockwise positive). """
    x_m: float
    y_m: float
    heading_rad: float


def pick_distance(cfg: Config) -> float :
    """ Robot centre to item centre at the pick: the turntable offset plus the arm's nominal reach. """
    return (cfg.arm.nominal_reach_from_center_m)


def cell_band(cfg: Config, item: Item) -> tuple[float, float] :
    """
    (closest, farthest) distance from the item where an approach cell may be.
    Closest: at the pick distance, and far enough that turning on the spot doesn't hit the item
             (turn radius + item radius + approach_clearance_m). The final move is therefore always forward.
    Farthest: pick distance + approach_move_max_m.
    """
    closest = max(pick_distance(cfg), item_disk_radius(cfg, item))
    return (closest, pick_distance(cfg) + cfg.safety.approach_move_max_m)


def pick_pose(grid: Grid, cfg: Config, cell: int, item: Item) -> PickPose :
    """ The pose the final move from this approach cell ends at: on the line from the cell to the item. """
    x, y = grid.cell_to_world(*grid.cell_from_id(cell))
    dx, dy = item.x_m - x, item.y_m - y
    distance = math.hypot(dx, dy)
    if distance == 0 :
        raise ValueError(f"cell {grid.cell_from_id(cell)} is at the item itself, so there is no direction to face")
    back = pick_distance(cfg) / distance
    return PickPose(
        x_m = item.x_m - dx * back,
        y_m = item.y_m - dy * back,
        heading_rad = math.atan2(dy, dx)
    )


def approach_cells(grid: Grid, cfg: Config, item: Item) -> tuple[int, ...] :
    """
    Every cell where the grid path may end for this item:
      1. the distance to the item is inside cell_band()
      2. the cell is free (the robot can be there and turn on the spot)
      3. the straight final move from the cell to the pick pose stays in free space and out of
         every other item's disk (it may enter this item's own disk: it is driving up to it)
      4. at the pick pose, the arm's sweep circle (centred on the turntable axis) is clear:
         clearance at the axis >= sweep_clearance_m
    Returns sorted flat ids. Empty when the item can't be picked from anywhere.
    """
    if not _fits_in_front(cfg, item) :
        return ()
    closest, farthest = cell_band(cfg, item)

    # Only cells within `farthest` of the item can qualify: look at that square of cells, clipped to the grid.
    ix_lo, iy_lo = grid.world_to_cell(item.x_m - farthest, item.y_m - farthest)
    ix_hi, iy_hi = grid.world_to_cell(item.x_m + farthest, item.y_m + farthest)
    ix_lo, iy_lo = max(ix_lo, 0), max(iy_lo, 0)
    ix_hi, iy_hi = min(ix_hi, grid.nx - 1), min(iy_hi, grid.ny - 1)
    if ix_lo > ix_hi or iy_lo > iy_hi :
        return ()

    ixs, iys = np.meshgrid(np.arange(ix_lo, ix_hi + 1), np.arange(iy_lo, iy_hi + 1))
    xs = (ixs + 0.5) * grid.cell_m
    ys = (iys + 0.5) * grid.cell_m
    distance = np.hypot(item.x_m - xs, item.y_m - ys)
    keep = (distance >= closest) & (distance <= farthest) & grid.free[iys, ixs]
    if not keep.any() :
        return ()

    xs, ys, distance = xs[keep], ys[keep], distance[keep]
    ixs, iys = ixs[keep], iys[keep]
    ux = (item.x_m - xs) / distance   # unit vector from the cell toward the item
    uy = (item.y_m - ys) / distance

    # 4. Arm sweep at the pick pose. The axis sits reach_nominal_m short of the item, on the same line.
    axis_x = item.x_m - ux * cfg.arm.reach_nominal_m
    axis_y = item.y_m - uy * cfg.arm.reach_nominal_m
    ok = grid.clearance_at(axis_x, axis_y) >= cfg.sweep_clearance_m

    # 3. Final move: sample the segment from the cell centre to the pick pose. One column per sample.
    move = distance - pick_distance(cfg)
    samples = math.ceil(cfg.safety.approach_move_max_m / (_MOVE_SAMPLE_FRACTION * grid.cell_m)) + 1
    t = np.linspace(0.0, 1.0, samples)
    path_x = xs[:, None] + ux[:, None] * move[:, None] * t[None, :]
    path_y = ys[:, None] + uy[:, None] * move[:, None] * t[None, :]
    ok &= np.all(grid.clearance_at(path_x, path_y) >= grid.inflation_radius_m, axis=1)
    ok &= ~np.any(grid.in_item_disk(path_x, path_y, ignore = item.id), axis=1)

    cells = iys[ok] * grid.nx + ixs[ok]
    return tuple(sorted(int(c) for c in cells))


def plan_approaches(grid: Grid, cfg: Config, items) -> tuple[tuple[Approach, ...], tuple[Skipped, ...]] :
    """ Approach cells for every item, in input order. Items that can't be collected go in the second tuple, with a reason. """
    approaches = []
    skipped = []
    for item in items :
        reason = _skip_reason(grid, cfg, item)
        if reason is not None :
            skipped.append(reason)
            continue
        cells = approach_cells(grid, cfg, item)
        if not cells :
            closest, farthest = cell_band(cfg, item)
            skipped.append(Skipped(
                item_id = item.id,
                reason = NO_APPROACH_CELL,
                detail = f"no free cell {closest:.2f}-{farthest:.2f} m from ({item.x_m}, {item.y_m}) with a clear "
                         f"final move and a clear arm sweep ({cfg.sweep_clearance_m:.3f} m around the turntable axis)"
            ))
            continue
        approaches.append(Approach(item_id = item.id, cells = cells))
    return (tuple(approaches), tuple(skipped))


def _fits_in_front(cfg: Config, item: Item) -> bool :
    """ At the pick pose, the front face must stay approach_clearance_m away from the item's edge. """
    return (pick_distance(cfg) >= cfg.robot.half_length_m + item.radius_m + cfg.safety.approach_clearance_m)


def _skip_reason(grid: Grid, cfg: Config, item: Item) -> Skipped | None :
    """ The first reason this item can't be collected at all, checked before searching for cells. """
    if not (0 <= item.x_m <= grid.width_m and 0 <= item.y_m <= grid.height_m) :
        return Skipped(
            item_id = item.id,
            reason = OUTSIDE_MAP,
            detail = f"({item.x_m}, {item.y_m}) is outside the {grid.width_m} x {grid.height_m} m map"
        )
    if item.weight_kg > cfg.items.payload_limit_kg :
        return Skipped(
            item_id = item.id,
            reason = TOO_HEAVY,
            detail = f"{item.weight_kg} kg is over the {cfg.items.payload_limit_kg} kg payload limit"
        )
    if not _fits_in_front(cfg, item) :
        limit = pick_distance(cfg) - cfg.robot.half_length_m - cfg.safety.approach_clearance_m
        return Skipped(
            item_id = item.id,
            reason = TOO_BIG,
            detail = f"radius {item.radius_m} m is over {limit:.3f} m: the front face would be within "
                     f"{cfg.safety.approach_clearance_m} m of the item at the pick pose"
        )
    if grid.clearance_at(item.x_m, item.y_m) < 0 :
        return Skipped(
            item_id = item.id,
            reason = INSIDE_OBSTACLE,
            detail = f"({item.x_m}, {item.y_m}) is inside an obstacle"
        )
    return None
