"""Tests for walle_planner.approach: where the grid path ends so the arm can pick up an item.

Default arm v4 values: the robot picks with its centre 0.64 m from the item
(turntable 0.24 m ahead + nominal reach 0.40 m). An approach cell must be far
enough that turning on the spot doesn't hit the item (turn radius 0.602 + item
radius + 0.05 = 0.692 m for a 0.04 m item) and at most 0.25 m further than the
pick distance (0.89 m). The arm sweep at the pick pose needs 0.734 m of
clearance around the turntable axis (0.584 + 0.15).

Around an item at (2.5, 2.5) with 0.25 m cells, cell centres sit at offsets
of 0.125, 0.375, 0.625, 0.875 m, giving these distances:
    (0.125, 0.625) 0.637  too close     (0.375, 0.625) 0.729  in
    (0.625, 0.625) 0.884  in            (0.125, 0.875) 0.884  in
    (0.375, 0.875) 0.952  too far
so each quadrant has 5 cells in the band: 20 in total.
"""

import math
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from walle_planner.approach import (
    INSIDE_OBSTACLE,
    NO_APPROACH_CELL,
    OUTSIDE_MAP,
    TOO_BIG,
    TOO_HEAVY,
    Approach,
    PickPose,
    approach_cells,
    cell_band,
    pick_distance,
    pick_pose,
    plan_approaches,
)
from walle_planner.config import config_from_dict, load_config
from walle_planner.grid import Grid, build_grid, item_disk_radius
from walle_planner.world import CircleObstacle, Item, PolygonObstacle, load_world

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
EXAMPLE_MAP = REPO_ROOT / "maps" / "example.yaml"


def make_config(width=5.0, height=5.0, boundary=False, **safety):
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    data["grid"].update(width_m=width, height_m=height, boundary_is_obstacle=boundary)
    data["safety"].update(safety)
    return config_from_dict(data)


def make_grid(cfg, obstacles=()) -> Grid:
    return Grid(
        width_m=cfg.grid.width_m,
        height_m=cfg.grid.height_m,
        cell_m=cfg.grid.cell_m,
        boundary_is_obstacle=cfg.grid.boundary_is_obstacle,
        inflation_radius_m=cfg.inflation_radius_m,
        obstacles=obstacles,
    )


def item(x=2.5, y=2.5, weight=0.02, radius=0.04, item_id="can") -> Item:
    return Item(id=item_id, x_m=x, y_m=y, weight_kg=weight, radius_m=radius)


def offsets(grid: Grid, cells, it: Item) -> set[tuple[float, float]]:
    """(|dx|, |dy|) of each cell centre from the item, rounded, to compare against the table above."""
    out = set()
    for c in cells:
        x, y = grid.cell_to_world(*grid.cell_from_id(c))
        out.add((round(abs(x - it.x_m), 3), round(abs(y - it.y_m), 3)))
    return out


def reference_cells(grid: Grid, cfg, it: Item) -> set[int]:
    """The same four rules as approach_cells(), as a plain loop with a much finer final-move check."""
    pick = cfg.arm.axis_ahead_of_center_m + cfg.arm.reach_nominal_m
    near = max(pick, math.hypot(cfg.robot.length_m / 2, cfg.robot.width_m / 2) + it.radius_m + cfg.safety.approach_clearance_m)
    far = pick + cfg.safety.approach_move_max_m
    found = set()
    for iy in range(grid.ny):
        for ix in range(grid.nx):
            x, y = grid.cell_to_world(ix, iy)
            d = math.hypot(it.x_m - x, it.y_m - y)
            if not (near <= d <= far) or not grid.is_free(ix, iy):
                continue
            ux, uy = (it.x_m - x) / d, (it.y_m - y) / d
            if grid.clearance_at(it.x_m - ux * cfg.arm.reach_nominal_m, it.y_m - uy * cfg.arm.reach_nominal_m) < cfg.sweep_clearance_m:
                continue
            steps = 100
            if all(
                grid.clearance_at(x + ux * (d - pick) * k / steps, y + uy * (d - pick) * k / steps) >= grid.inflation_radius_m
                for k in range(steps + 1)
            ):
                found.add(grid.cell_id(ix, iy))
    return found


# --- distances and poses ---------------------------------------------------------


def test_default_pick_distance_and_band():
    cfg = load_config(DEFAULT_CONFIG)
    assert pick_distance(cfg) == pytest.approx(0.64)
    near, far = cell_band(cfg, item())
    assert near == pytest.approx(math.hypot(0.49, 0.35) + 0.04 + 0.05)  # 0.692: turning clear of the item
    assert far == pytest.approx(0.89)


def test_band_near_end_is_pick_distance_when_turning_is_not_the_limit():
    # A shorter robot turns inside 0.64 m, so the near end falls back to the pick distance itself.
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    data["robot"].update(length_m=0.80, width_m=0.50)  # turn radius 0.472
    cfg = config_from_dict(data)
    assert cell_band(cfg, item())[0] == pytest.approx(0.64)


def test_open_map_has_the_20_hand_counted_cells():
    cfg = make_config()
    grid = make_grid(cfg)
    cells = approach_cells(grid, cfg, item())
    assert len(cells) == 20
    assert list(cells) == sorted(cells)
    assert offsets(grid, cells, item()) == {(0.375, 0.625), (0.625, 0.375), (0.625, 0.625), (0.125, 0.875), (0.875, 0.125)}


def test_rows_by_hand():
    # Row iy = 10 (dy = 0.125): only dx = 0.875 is in the band -> ix 6 and 13.
    # Row iy = 11 (dy = 0.375): only dx = 0.625 is in the band -> ix 7 and 12.
    cfg = make_config()
    grid = make_grid(cfg)
    cells = set(approach_cells(grid, cfg, item()))
    assert {ix for ix in range(grid.nx) if grid.cell_id(ix, 10) in cells} == {6, 13}
    assert {ix for ix in range(grid.nx) if grid.cell_id(ix, 11) in cells} == {7, 12}


def test_pick_pose_is_on_the_line_at_pick_distance():
    cfg = make_config()
    grid = make_grid(cfg)
    it = item()
    cell = grid.cell_id(13, 10)  # centre (3.375, 2.625)
    pose = pick_pose(grid, cfg, cell, it)
    assert isinstance(pose, PickPose)
    assert math.hypot(pose.x_m - it.x_m, pose.y_m - it.y_m) == pytest.approx(0.64)
    assert pose.heading_rad == pytest.approx(math.atan2(-0.125, -0.875))  # facing the item: west, slightly south
    # The pose is between the cell and the item: moving from the cell along the heading reaches it.
    move = math.hypot(3.375 - it.x_m, 2.625 - it.y_m) - 0.64
    assert pose.x_m == pytest.approx(3.375 + move * math.cos(pose.heading_rad))
    assert pose.y_m == pytest.approx(2.625 + move * math.sin(pose.heading_rad))


def test_pick_pose_at_the_item_itself_rejected():
    cfg = make_config()
    grid = make_grid(cfg)
    with pytest.raises(ValueError, match="no direction"):
        pick_pose(grid, cfg, grid.cell_id(10, 10), item(x=2.625, y=2.625))


# --- band limits -------------------------------------------------------------


def test_shorter_final_move_keeps_only_the_inner_ring():
    # approach_move_max_m 0.10 -> far end 0.74 m: only the 0.729 m offsets remain, 2 per quadrant.
    cfg = make_config(approach_move_max_m=0.10)
    grid = make_grid(cfg)
    cells = approach_cells(grid, cfg, item())
    assert len(cells) == 8
    assert offsets(grid, cells, item()) == {(0.375, 0.625), (0.625, 0.375)}


def test_bigger_item_pushes_the_near_end_out():
    # radius 0.09 -> near end 0.602 + 0.09 + 0.05 = 0.742 m: the 0.729 m offsets drop out.
    cfg = make_config()
    grid = make_grid(cfg)
    cells = approach_cells(grid, cfg, item(radius=0.09))
    assert offsets(grid, cells, item()) == {(0.625, 0.625), (0.125, 0.875), (0.875, 0.125)}


def test_item_too_big_for_the_front_face_gives_no_cells():
    # Pick distance 0.64 - front face 0.49 - clearance 0.05 leaves 0.10 m for the item radius.
    cfg = make_config()
    assert approach_cells(make_grid(cfg), cfg, item(radius=0.11)) == ()


# --- obstacles: sweep and final move -------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_matches_reference_with_obstacles(seed):
    rng = random.Random(seed)
    cfg = make_config(width=6.0, height=6.0, boundary=True)
    obstacles = tuple(
        CircleObstacle(id=f"o{k}", x_m=rng.uniform(1, 5), y_m=rng.uniform(1, 5), radius_m=rng.uniform(0.1, 0.4))
        for k in range(3)
    )
    grid = make_grid(cfg, obstacles)
    it = item(x=rng.uniform(1.5, 4.5), y=rng.uniform(1.5, 4.5))
    assert set(approach_cells(grid, cfg, it)) == reference_cells(grid, cfg, it)


def test_sweep_rule_rejects_a_free_cell():
    # A thin post 0.35 m north of the item. Approaching from the south, the robot and its final move are
    # far from the post, but the arm axis at the pick pose is only ~0.70 m from it (< 0.734).
    cfg = make_config()
    post = CircleObstacle(id="post", x_m=2.5, y_m=2.85, radius_m=0.05)
    grid = make_grid(cfg, (post,))
    it = item()
    south = grid.cell_id(*grid.world_to_cell(2.6, 1.6))  # cell (10, 6), centre (2.625, 1.625), 0.884 m away
    ix, iy = grid.cell_from_id(south)
    assert grid.is_free(ix, iy)
    pose = pick_pose(grid, cfg, south, it)
    assert grid.clearance_at(pose.x_m, pose.y_m) >= grid.inflation_radius_m  # final move end is fine
    axis = (pose.x_m + 0.24 * math.cos(pose.heading_rad), pose.y_m + 0.24 * math.sin(pose.heading_rad))
    assert grid.clearance_at(*axis) < cfg.sweep_clearance_m  # ...but the arm would hit the post
    assert south not in approach_cells(grid, cfg, it)


def test_final_move_rule_rejects_a_free_cell():
    # Put a small post 0.75 m sideways from the pick pose of cell (13, 10), radius 0.005. Only the END of
    # the final move is too close (0.745 < 0.752): the cell (0.784), the halfway point (0.755) and the
    # arm axis (0.783 >= 0.734) are all fine. So this also catches a check that skips the end of the move.
    cfg = make_config()
    it = item()
    grid0 = make_grid(cfg)
    cell = grid0.cell_id(13, 10)
    pose = pick_pose(grid0, cfg, cell, it)
    nx, ny = math.sin(pose.heading_rad), -math.cos(pose.heading_rad)  # perpendicular to the heading
    post = CircleObstacle(id="post", x_m=pose.x_m + 0.75 * nx, y_m=pose.y_m + 0.75 * ny, radius_m=0.005)
    grid = make_grid(cfg, (post,))
    assert grid.is_free(13, 10)
    assert grid.clearance_at(pose.x_m, pose.y_m) < grid.inflation_radius_m
    cx, cy = grid.cell_to_world(13, 10)
    assert grid.clearance_at((cx + pose.x_m) / 2, (cy + pose.y_m) / 2) >= grid.inflation_radius_m
    axis = (pose.x_m + 0.24 * math.cos(pose.heading_rad), pose.y_m + 0.24 * math.sin(pose.heading_rad))
    assert grid.clearance_at(*axis) >= cfg.sweep_clearance_m
    assert cell not in approach_cells(grid, cfg, it)
    assert cell in approach_cells(grid0, cfg, it)


def test_other_item_blocks_cells_in_its_disk_but_own_disk_does_not():
    # can-b sits 1.0 m east of can-a. Its disk (0.692 m) covers some of can-a's east-side cells,
    # but can-a's own disk never blocks can-a's approach cells (they start exactly at its radius).
    cfg = make_config()
    a, b = item(item_id="a"), item(x=3.5, item_id="b")
    open_cells = set(approach_cells(make_grid(cfg), cfg, a))
    grid = make_grid(cfg)
    grid.add_item_disk("a", a.x_m, a.y_m, item_disk_radius(cfg, a))
    assert set(approach_cells(grid, cfg, a)) == open_cells  # own disk: no effect
    grid.add_item_disk("b", b.x_m, b.y_m, item_disk_radius(cfg, b))
    with_b = set(approach_cells(grid, cfg, a))
    assert with_b < open_cells
    for cell in open_cells - with_b:
        x, y = grid.cell_to_world(*grid.cell_from_id(cell))
        assert x > 2.5  # only east-side cells were lost


def test_final_move_must_not_run_over_another_item():
    # Cell (13, 10) drives west toward can-a. A second can whose disk covers the END of that move
    # (but not the cell itself) must reject the cell.
    cfg = make_config()
    a = item(item_id="a")
    grid = make_grid(cfg)
    cell = grid.cell_id(13, 10)
    pose = pick_pose(grid, cfg, cell, a)
    nx, ny = math.sin(pose.heading_rad), -math.cos(pose.heading_rad)
    b = item(x=pose.x_m + 0.68 * nx, y=pose.y_m + 0.68 * ny, item_id="b")  # 0.68 < 0.692 from the pose
    grid.add_item_disk("b", b.x_m, b.y_m, item_disk_radius(cfg, b))
    assert grid.is_free(13, 10)  # the cell is outside b's disk...
    assert cell not in approach_cells(grid, cfg, a)  # ...but the final move ends inside it


def test_every_cell_meets_all_rules_on_the_example_map():
    cfg = load_config(DEFAULT_CONFIG)
    world = load_world(EXAMPLE_MAP)
    grid = build_grid(cfg, world)
    for it in world.items:
        cells = approach_cells(grid, cfg, it)
        assert cells
        for cell in cells:
            ix, iy = grid.cell_from_id(cell)
            x, y = grid.cell_to_world(ix, iy)
            assert grid.is_free(ix, iy)
            assert 0.692 - 1e-3 <= math.hypot(it.x_m - x, it.y_m - y) <= 0.89 + 1e-9
            pose = pick_pose(grid, cfg, cell, it)
            axis = (pose.x_m + 0.24 * math.cos(pose.heading_rad), pose.y_m + 0.24 * math.sin(pose.heading_rad))
            assert grid.clearance_at(*axis) >= cfg.sweep_clearance_m
            assert grid.clearance_at(pose.x_m, pose.y_m) >= grid.inflation_radius_m


def test_item_in_a_walled_corner_has_no_approach():
    cfg = make_config(boundary=True)
    assert approach_cells(make_grid(cfg), cfg, item(x=0.3, y=0.3)) == ()


@pytest.mark.parametrize("gap, expected", [(0.25, False), (0.40, True)])
def test_minimum_gap_to_a_wall(gap, expected):
    # Head-on to a wall: the axis must be 0.734 m from it and sits 0.40 m short of the item,
    # so the item needs ~0.33 m. Grid rounding moves the real threshold a little.
    cfg = make_config(width=10.0, height=10.0, boundary=True)
    assert bool(approach_cells(make_grid(cfg), cfg, item(x=5.03, y=gap))) == expected


@pytest.mark.parametrize("x, y", [(0.1, 2.5), (4.9, 2.5), (2.5, 0.1), (2.5, 4.9), (4.95, 4.95)])
def test_item_near_map_edge_without_boundary_is_clipped_not_crashed(x, y):
    cfg = make_config(boundary=False)
    grid = make_grid(cfg)
    cells = approach_cells(grid, cfg, item(x=x, y=y))
    assert cells
    assert all(0 <= c < grid.cell_count for c in cells)
    assert set(cells) == reference_cells(grid, cfg, item(x=x, y=y))


# --- plan_approaches and skip reasons -------------------------------------------


def test_example_map_items_all_have_approaches():
    cfg = load_config(DEFAULT_CONFIG)
    world = load_world(EXAMPLE_MAP)
    approaches, skipped = plan_approaches(build_grid(cfg, world), cfg, world.items)
    assert skipped == ()
    assert [a.item_id for a in approaches] == ["can-1", "bottle-1"]
    assert all(isinstance(a, Approach) and a.cells for a in approaches)


@pytest.mark.parametrize(
    "it, reason",
    [
        (item(x=-1.0), OUTSIDE_MAP),
        (item(y=5.5), OUTSIDE_MAP),
        (item(weight=0.6), TOO_HEAVY),
        (item(radius=0.11), TOO_BIG),
        (item(x=1.0, y=1.0), INSIDE_OBSTACLE),  # inside the square below
        (item(x=2.5, y=4.9), NO_APPROACH_CELL),  # too close to the boundary wall
    ],
)
def test_skip_reasons(it, reason):
    cfg = make_config(boundary=True)
    square = PolygonObstacle(id="sq", points_m=((0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)))
    approaches, skipped = plan_approaches(make_grid(cfg, (square,)), cfg, [it])
    assert approaches == ()
    assert len(skipped) == 1
    assert skipped[0].item_id == it.id
    assert skipped[0].reason == reason
    assert skipped[0].detail


def test_weight_exactly_at_limit_is_collected():
    cfg = make_config()
    approaches, skipped = plan_approaches(make_grid(cfg), cfg, [item(weight=0.5)])
    assert skipped == ()
    assert len(approaches) == 1


def test_order_is_kept_and_skips_are_separate():
    cfg = make_config()
    items = [item(item_id="a"), item(item_id="b", weight=9.0), item(item_id="c", x=2.0)]
    approaches, skipped = plan_approaches(make_grid(cfg), cfg, items)
    assert [a.item_id for a in approaches] == ["a", "c"]
    assert [s.item_id for s in skipped] == ["b"]
