"""Tests for waypoints.py (route building and smoothing), planner.py (the whole pipeline),
cli.py (command line), synthetic.py (random maps) and CostTable.subset().
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from walle_planner.approach import NO_APPROACH_CELL, TOO_HEAVY, pick_pose, plan_approaches
from walle_planner.cli import main
from walle_planner.config import config_from_dict, load_config
from walle_planner.costs import HOME, build_cost_table
from walle_planner.grid import Grid, build_grid, item_disk_radius
from walle_planner.ordering import HELD_KARP, NO_ITEMS, SIMULATED_ANNEALING
from walle_planner.planner import UNREACHABLE, MissionPlan, PlanError, plan_mission
from walle_planner.search import GridGraph
from walle_planner.synthetic import random_map
from walle_planner.waypoints import (
    BackOff,
    Drive,
    FinalApproach,
    Pick,
    RouteError,
    build_route,
    polyline_length,
    segment_is_clear,
    smooth,
)
from walle_planner.waypoints import _leg
from walle_planner.world import CircleObstacle, PolygonObstacle, world_from_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
EXAMPLE_MAP = REPO_ROOT / "maps" / "example.yaml"


def make_config(**ordering):
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    data["ordering"].update(ordering)
    return config_from_dict(data)


def world(items=(), obstacles=(), home=(25.0, 1.5)):
    return world_from_dict({
        "frame": "local_en",
        "home": {"x_m": home[0], "y_m": home[1]},
        "obstacles": list(obstacles),
        "items": [
            {"id": i, "x_m": x, "y_m": y, "weight_kg": w, "radius_m": 0.04}
            for i, x, y, w in items
        ],
    })


def box(name, x0, y0, x1, y1):
    return {"id": name, "type": "polygon", "points_m": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


# --- smoothing -------------------------------------------------------------------


def test_straight_cell_run_smooths_to_its_two_ends():
    grid = Grid(10.0, 10.0, 0.25, False, 0.5)
    points = [((ix + 0.5) * 0.25, 5.125) for ix in range(4, 30)]
    assert smooth(grid, points) == [points[0], points[-1]]


def test_corner_around_an_obstacle_is_kept():
    # A wall from y = 0 to 6 at x = 5. An L-shaped path that goes up past its end and back down
    # can't be replaced by a straight line through the wall.
    grid = Grid(10.0, 10.0, 0.5, False, 0.3, (PolygonObstacle("wall", ((4.9, 0.0), (5.1, 0.0), (5.1, 6.0), (4.9, 6.0))),))
    points = [(2.25, 2.25), (2.25, 7.25), (7.75, 7.25), (7.75, 2.25)]
    smoothed = smooth(grid, points)
    assert smoothed[0] == points[0] and smoothed[-1] == points[-1]
    assert len(smoothed) >= 3
    for a, b in zip(smoothed, smoothed[1:]):
        assert segment_is_clear(grid, a, b)
    assert polyline_length(smoothed) <= polyline_length(points) + 1e-9


def test_smoothing_never_lengthens_and_keeps_ends():
    grid = Grid(10.0, 10.0, 0.25, False, 0.5, (CircleObstacle("t", 5.0, 5.0, 1.0),))
    points = [(1.125, 1.125), (2.125, 3.125), (3.125, 7.125), (6.125, 8.875), (8.875, 8.875)]
    smoothed = smooth(grid, points)
    assert smoothed[0] == points[0] and smoothed[-1] == points[-1]
    assert polyline_length(smoothed) <= polyline_length(points) + 1e-9


@pytest.mark.parametrize("points", [[], [(1.0, 1.0)], [(1.0, 1.0), (2.0, 1.0)]])
def test_short_paths_are_unchanged(points):
    assert smooth(Grid(5.0, 5.0, 0.5, False, 0.1), points) == points


def exact_segment_is_clear(grid, a, b):
    """The slow way: every sample checked with exact geometry. Reference for the fast path."""
    length = math.dist(a, b)
    t = np.linspace(0.0, 1.0, max(2, math.ceil(length / (0.25 * grid.cell_m)) + 1))
    xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    return bool(np.all(grid.clearance_at(xs, ys) >= grid.inflation_radius_m) and not np.any(grid.in_item_disk(xs, ys)))


def test_fast_segment_check_matches_exact_check_on_random_segments():
    import random
    cfg = load_config(DEFAULT_CONFIG)
    w = world_from_dict(random_map(seed=3, items=17, obstacles=15))
    grid = build_grid(cfg, w)
    rng = random.Random(0)
    clear = 0
    for _ in range(600):
        a = (rng.uniform(-1, 51), rng.uniform(-1, 51))
        b = (a[0] + rng.uniform(-8, 8), a[1] + rng.uniform(-8, 8))
        fast = segment_is_clear(grid, a, b)
        assert fast == exact_segment_is_clear(grid, a, b), (a, b)
        clear += fast
    assert 50 < clear < 550  # both outcomes were exercised


def test_surely_free_cells_are_really_free_everywhere_inside():
    cfg = load_config(DEFAULT_CONFIG)
    grid = build_grid(cfg, world_from_dict(random_map(seed=4, items=10, obstacles=12)))
    ys, xs = np.nonzero(grid._surely_free_mask())
    # The four corners of every surely-free cell must pass the exact check.
    for dx in (0.0, 0.999):
        for dy in (0.0, 0.999):
            px, py = (xs + dx) * grid.cell_m, (ys + dy) * grid.cell_m
            assert np.all(grid.clearance_at(px, py) >= grid.inflation_radius_m)
            assert not np.any(grid.in_item_disk(px, py))


def test_surely_free_mask_follows_grid_changes():
    grid = Grid(10.0, 10.0, 0.5, False, 0.3)
    assert grid.surely_free_at(5.1, 5.1)
    grid.add_item_disk("can", 5.0, 5.0, 0.5)
    assert not grid.surely_free_at(5.1, 5.1)
    grid.remove_item_disk("can")
    assert grid.surely_free_at(5.1, 5.1)
    grid.add_blocked_disk(5.0, 5.0, 0.2, "post")
    assert not grid.surely_free_at(5.1, 5.1)
    assert not grid.surely_free_at(-0.1, 5.0)  # outside the grid: always "check exactly"


def test_segment_blocked_by_item_disk():
    grid = Grid(10.0, 10.0, 0.5, False, 0.1)
    assert segment_is_clear(grid, (1.0, 5.0), (9.0, 5.0))
    grid.add_item_disk("can", 5.0, 5.3, 0.692)
    assert not segment_is_clear(grid, (1.0, 5.0), (9.0, 5.0))


# --- choosing the approach cell (look-ahead) --------------------------------------


def open_graph():
    grid = Grid(5.0, 5.0, 1.0, False, 0.01)
    return grid, GridGraph(grid)


def test_without_look_ahead_the_nearest_goal_wins_ties_to_lowest_id():
    grid, graph = open_graph()
    goals = (grid.cell_id(2, 0), grid.cell_id(0, 2))  # both 2 m from (0, 0); ids 2 and 10
    cells, goal = _leg(graph, grid.cell_id(0, 0), goals, None)
    assert goal == grid.cell_id(2, 0)
    assert cells[0] == grid.cell_id(0, 0) and cells[-1] == goal


def test_look_ahead_prefers_the_goal_nearer_the_next_stop():
    grid, graph = open_graph()
    goals = (grid.cell_id(2, 0), grid.cell_id(0, 2))
    next_map = np.full(grid.cell_count, 10.0)
    next_map[grid.cell_id(0, 2)] = 1.0  # the next stop is close to (0, 2)
    _, goal = _leg(graph, grid.cell_id(0, 0), goals, next_map)
    assert goal == grid.cell_id(0, 2)


def test_look_ahead_trades_a_longer_leg_for_a_shorter_next_one():
    grid, graph = open_graph()
    near, far = grid.cell_id(1, 0), grid.cell_id(4, 0)  # 1 m and 4 m from (0, 0)
    next_map = np.full(grid.cell_count, 0.0)
    next_map[near] = 5.0  # 1 + 5 = 6 > 4 + 0 = 4
    _, goal = _leg(graph, grid.cell_id(0, 0), (near, far), next_map)
    assert goal == far


def test_look_ahead_avoids_a_goal_the_next_stop_cannot_be_reached_from():
    grid, graph = open_graph()
    near, far = grid.cell_id(1, 0), grid.cell_id(4, 0)
    next_map = np.zeros(grid.cell_count)
    next_map[near] = np.inf
    assert _leg(graph, grid.cell_id(0, 0), (near, far), next_map)[1] == far
    next_map[far] = np.inf  # unknown from every candidate: fall back to the nearest
    assert _leg(graph, grid.cell_id(0, 0), (near, far), next_map)[1] == near


def test_no_reachable_goal_gives_none():
    grid = Grid(5.0, 5.0, 1.0, False, 0.01, (PolygonObstacle("wall", ((2, 0), (3, 0), (3, 5), (2, 5))),))
    graph = GridGraph(grid)
    assert _leg(graph, grid.cell_id(0, 0), (grid.cell_id(4, 0),), np.zeros(grid.cell_count)) == (None, None)
    assert _leg(graph, grid.cell_id(0, 0), (grid.cell_id(4, 0),), None) == (None, None)


def test_look_ahead_shortens_routes_on_random_maps():
    cfg = load_config(DEFAULT_CONFIG)
    total_with, total_without = 0.0, 0.0
    for seed in range(1, 4):
        w = world_from_dict(random_map(seed=seed, items=12, obstacles=10))
        plan = plan_mission(cfg, w)
        grid = build_grid(cfg, w)
        approaches, _ = plan_approaches(grid, cfg, w.items)
        plain = build_route(grid, cfg, {i.id: i for i in w.items}, {a.item_id: a for a in approaches},
                            plan.tour.item_ids, plan.table.cells[0][0])
        total_with += plan.route.grid_distance_m
        total_without += plain.grid_distance_m
    assert total_with < total_without


# --- build_route -----------------------------------------------------------------


def replay_is_safe(cfg, w, route):
    """Replay the route on a fresh grid: every straight move clear at the time, item disks removed as collected."""
    grid = build_grid(cfg, w)
    for step in route.steps:
        if isinstance(step, Drive):
            for a, b in zip(step.points, step.points[1:]):
                if not segment_is_clear(grid, a, b):
                    # One grid move is allowed even if a sample dips (see smooth()); anything longer must be clear.
                    assert math.dist(a, b) <= grid.cell_m * math.sqrt(2) + 1e-9, f"unsafe segment {a} -> {b}"
        elif isinstance(step, BackOff):
            grid.remove_item_disk(step.item_id)


def test_example_route_has_the_expected_step_pattern():
    cfg = load_config(DEFAULT_CONFIG)
    plan = plan_mission(cfg, world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text())))
    kinds = [type(s) for s in plan.route.steps]
    assert kinds == [Drive, FinalApproach, Pick, BackOff] * 2 + [Drive]
    assert [s.item_id for s in plan.route.steps if isinstance(s, Pick)] == list(plan.tour.item_ids)


def test_route_steps_join_up():
    cfg = load_config(DEFAULT_CONFIG)
    w = world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text()))
    plan = plan_mission(cfg, w)
    grid = build_grid(cfg, w)
    home = grid.cell_to_world(*grid.world_to_cell(w.home.x_m, w.home.y_m))
    here = home
    items = {i.id: i for i in w.items}
    for step in plan.route.steps:
        if isinstance(step, Drive):
            assert step.points[0] == here
            here = step.points[-1]
        elif isinstance(step, FinalApproach):
            assert step.start == here
            it = items[step.item_id]
            assert math.hypot(step.pose.x_m - it.x_m, step.pose.y_m - it.y_m) == pytest.approx(0.64)
            assert step.length_m == pytest.approx(math.dist(step.start, (step.pose.x_m, step.pose.y_m)))
        elif isinstance(step, BackOff):
            assert step.end == here  # back where the final approach started
    assert here == home


def test_route_distances_add_up():
    cfg = load_config(DEFAULT_CONFIG)
    plan = plan_mission(cfg, world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text())))
    drives = sum(s.length_m for s in plan.route.steps if isinstance(s, Drive))
    moves = sum(s.length_m for s in plan.route.steps if isinstance(s, (FinalApproach, BackOff)))
    assert plan.route.grid_distance_m == pytest.approx(drives)
    assert plan.route.total_distance_m == pytest.approx(drives + moves)
    for s in plan.route.steps:
        if isinstance(s, Drive):
            assert s.length_m == pytest.approx(polyline_length(s.points))


def test_route_removes_collected_items_from_its_grid():
    cfg = load_config(DEFAULT_CONFIG)
    w = world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text()))
    grid = build_grid(cfg, w)
    approaches, _ = plan_approaches(grid, cfg, w.items)
    home = grid.cell_id(*grid.world_to_cell(w.home.x_m, w.home.y_m))
    build_route(grid, cfg, {i.id: i for i in w.items}, {a.item_id: a for a in approaches}, ("can-1",), home)
    assert set(grid.item_disks) == {"bottle-1"}  # can-1 collected, bottle-1 never visited


def test_route_error_when_a_leg_is_impossible():
    # Ask build_route to visit an item that is walled in: its approach cells exist but no path reaches them.
    walls = [box("s", 20, 20, 26, 20.2), box("n", 20, 25.8, 26, 26), box("w", 20, 20, 20.2, 26), box("e", 25.8, 20, 26, 26)]
    cfg = load_config(DEFAULT_CONFIG)
    w = world(items=[("inside", 23.0, 23.0, 0.1)], obstacles=walls)
    grid = build_grid(cfg, w)
    approaches, skipped = plan_approaches(grid, cfg, w.items)
    assert skipped == () and approaches[0].cells
    home = grid.cell_id(*grid.world_to_cell(w.home.x_m, w.home.y_m))
    with pytest.raises(RouteError, match="no path"):
        build_route(grid, cfg, {i.id: i for i in w.items}, {a.item_id: a for a in approaches}, ("inside",), home)


# --- plan_mission ------------------------------------------------------------------


def test_example_plan():
    cfg = load_config(DEFAULT_CONFIG)
    plan = plan_mission(cfg, world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text())))
    assert isinstance(plan, MissionPlan)
    assert sorted(plan.tour.item_ids) == ["bottle-1", "can-1"]
    assert plan.tour.method == HELD_KARP
    assert plan.skipped == ()
    assert plan.table.node_ids[0] == HOME
    assert set(plan.timings_s) == {"grid", "approach", "costs", "ordering", "route", "total"}
    assert plan.timings_s["total"] >= sum(v for k, v in plan.timings_s.items() if k != "total") - 1e-6
    replay_is_safe(cfg, world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text())), plan.route)


def test_no_items_is_an_empty_mission():
    plan = plan_mission(load_config(DEFAULT_CONFIG), world())
    assert plan.tour.method == NO_ITEMS
    assert len(plan.route.steps) == 1 and isinstance(plan.route.steps[0], Drive)
    assert plan.route.total_distance_m == 0.0


def test_skipped_items_are_reported_and_not_visited():
    w = world(items=[("ok", 10.0, 10.0, 0.1), ("heavy", 20.0, 10.0, 0.9), ("by-wall", 30.0, 49.8, 0.1)])
    plan = plan_mission(load_config(DEFAULT_CONFIG), w)
    assert plan.tour.item_ids == ("ok",)
    reasons = {s.item_id: s.reason for s in plan.skipped}
    assert reasons == {"heavy": TOO_HEAVY, "by-wall": NO_APPROACH_CELL}


def test_item_walled_in_is_unreachable():
    # A closed 6 x 6 m box of thin walls around one item: it has approach cells inside the box,
    # but no path from home gets in.
    walls = [box("s", 20, 20, 26, 20.2), box("n", 20, 25.8, 26, 26), box("w", 20, 20, 20.2, 26), box("e", 25.8, 20, 26, 26)]
    w = world(items=[("inside", 23.0, 23.0, 0.1), ("outside", 10.0, 10.0, 0.1)], obstacles=walls)
    plan = plan_mission(load_config(DEFAULT_CONFIG), w)
    assert plan.tour.item_ids == ("outside",)
    assert [(s.item_id, s.reason) for s in plan.skipped] == [("inside", UNREACHABLE)]
    assert plan.table.node_ids == (HOME, "outside")


@pytest.mark.parametrize("home", [(-1.0, 5.0), (25.0, 0.3), (10.0, 10.0)])
def test_bad_home_rejected(home):
    w = world(items=[("can", 10.2, 10.0, 0.1)], home=home)  # (10, 10) is inside the can's disk
    with pytest.raises(PlanError, match="home"):
        plan_mission(load_config(DEFAULT_CONFIG), w)


def test_load_toggle_reaches_the_tour():
    w = world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text()))
    assert plan_mission(make_config(load_aware=True), w).tour.load_aware is True
    assert plan_mission(make_config(load_aware=False), w).tour.load_aware is False


@pytest.mark.parametrize("n, method", [(17, HELD_KARP), (18, SIMULATED_ANNEALING)])
def test_full_size_random_maps(n, method):
    cfg = load_config(DEFAULT_CONFIG)
    w = world_from_dict(random_map(seed=n, items=n, obstacles=12))
    plan = plan_mission(cfg, w)
    assert plan.tour.method == method
    assert len(plan.tour.item_ids) + len(plan.skipped) == n
    assert len(set(plan.tour.item_ids)) == len(plan.tour.item_ids)
    assert plan.timings_s["total"] < 5.0  # PP-1 budget, on this machine
    replay_is_safe(cfg, w, plan.route)


# --- CostTable.subset ---------------------------------------------------------------


def test_cost_table_subset():
    cfg = load_config(DEFAULT_CONFIG)
    w = world_from_dict(yaml.safe_load(EXAMPLE_MAP.read_text()))
    grid = build_grid(cfg, w)
    approaches, _ = plan_approaches(grid, cfg, w.items)
    table = build_cost_table(GridGraph(grid), grid.cell_id(*grid.world_to_cell(2.0, 2.0)), approaches)
    sub = table.subset([2])
    assert sub.node_ids == (HOME, "bottle-1")
    assert sub.metres[0, 1] == table.metres[0, 2]
    assert sub.cells[1] == table.cells[2]
    swapped = table.subset([2, 1])
    assert swapped.node_ids == (HOME, "bottle-1", "can-1")
    assert swapped.metres[1, 2] == table.metres[2, 1]
    with pytest.raises(ValueError):
        table.subset([0])
    with pytest.raises(ValueError):
        table.subset([1, 1])


# --- synthetic maps ------------------------------------------------------------------


def test_random_map_is_repeatable_and_valid():
    a = random_map(seed=5, items=17, obstacles=12)
    b = random_map(seed=5, items=17, obstacles=12)
    assert a == b
    w = world_from_dict(a)
    assert len(w.items) == 17 and len(w.obstacles) == 12
    assert random_map(seed=6, items=17, obstacles=12) != a


def test_random_map_too_crowded_raises():
    with pytest.raises(ValueError, match="could not place"):
        random_map(seed=0, items=500, obstacles=0, width_m=10.0, height_m=10.0, home=(5.0, 1.5))


# --- command line --------------------------------------------------------------------


def test_cli_prints_a_plan(capsys):
    assert main([str(EXAMPLE_MAP), "--steps"]) == 0
    out = capsys.readouterr().out
    assert "items planned: 2" in out
    assert "home ->" in out
    assert "pick can-1" in out


def test_cli_load_flags_override_the_config(capsys):
    assert main([str(EXAMPLE_MAP), "--no-load"]) == 0
    assert "load off" in capsys.readouterr().out
    assert main([str(EXAMPLE_MAP), "--load"]) == 0
    assert "load on" in capsys.readouterr().out


def test_cli_reports_a_bad_map(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("frame: wrong\n")
    assert main([str(bad)]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_cli_writes_a_plot(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "plan.png"
    assert main([str(EXAMPLE_MAP), "--plot", str(out)]) == 0
    assert out.stat().st_size > 10_000
