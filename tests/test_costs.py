"""Tests for walle_planner.costs: the home/item distance table.

Small maps use 1 m cells (straight step 1, diagonal step sqrt(2)), as in test_search.py.
"""

import math
import random
from pathlib import Path

import numpy as np
import pytest

from walle_planner.approach import Approach, plan_approaches
from walle_planner.config import load_config
from walle_planner.costs import HOME, CostTable, build_cost_table
from walle_planner.grid import Grid, build_grid
from walle_planner.search import GridGraph, SearchError, find_path
from walle_planner.world import PolygonObstacle, load_world

REPO_ROOT = Path(__file__).resolve().parents[1]
SQRT2 = math.sqrt(2.0)


def grid_with_blocked(blocked=(), size=5) -> Grid:
    squares = tuple(
        PolygonObstacle(id=f"c{ix}_{iy}", points_m=((ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)))
        for ix, iy in blocked
    )
    return Grid(float(size), float(size), 1.0, False, 0.01, squares)


def ids(grid: Grid, *cells) -> tuple[int, ...]:
    return tuple(sorted(grid.cell_id(ix, iy) for ix, iy in cells))


def test_hand_computed_table():
    # home (0,0); item A stops at (4,0); item B can stop at (0,4) or (4,4).
    #   home -> A: 4        home -> B: min(4, 4*sqrt2) = 4        A -> B: min(4*sqrt2, 4) = 4
    grid = grid_with_blocked()
    approaches = (
        Approach(item_id="A", cells=ids(grid, (4, 0))),
        Approach(item_id="B", cells=ids(grid, (0, 4), (4, 4))),
    )
    table = build_cost_table(GridGraph(grid), grid.cell_id(0, 0), approaches)
    assert table.node_ids == (HOME, "A", "B")
    assert table.size == 3
    np.testing.assert_allclose(table.metres, [[0, 4, 4], [4, 0, 4], [4, 4, 0]])
    assert table.cells[0] == (grid.cell_id(0, 0),)
    assert table.cells[2] == approaches[1].cells


def test_obstacles_lengthen_the_table_entries():
    # Same wall with a gap as test_search: home (0,0) -> A at (4,0) costs 2*sqrt2 + 8.
    grid = grid_with_blocked([(2, 0), (2, 1), (2, 2), (2, 3)])
    table = build_cost_table(GridGraph(grid), grid.cell_id(0, 0), (Approach("A", ids(grid, (4, 0))),))
    assert table.metres[0, 1] == pytest.approx(2 * SQRT2 + 8)


def test_unreachable_item_is_inf():
    grid = grid_with_blocked([(2, iy) for iy in range(5)])
    table = build_cost_table(GridGraph(grid), grid.cell_id(0, 0), (Approach("far", ids(grid, (4, 0))),))
    assert math.isinf(table.metres[0, 1])
    assert math.isinf(table.metres[1, 0])


def test_no_items_gives_one_by_one_table():
    grid = grid_with_blocked()
    table = build_cost_table(GridGraph(grid), 0, ())
    assert table.node_ids == (HOME,)
    np.testing.assert_array_equal(table.metres, [[0.0]])


def test_table_is_read_only():
    grid = grid_with_blocked()
    table = build_cost_table(GridGraph(grid), 0, (Approach("A", (24,)),))
    with pytest.raises(ValueError):
        table.metres[0, 1] = 1.0


def test_blocked_home_rejected():
    grid = grid_with_blocked([(0, 0)])
    with pytest.raises(SearchError, match="blocked"):
        build_cost_table(GridGraph(grid), grid.cell_id(0, 0), ())


@pytest.mark.parametrize("seed", range(5))
def test_entries_match_best_pairwise_paths(seed):
    # Reference: every table entry is the cheapest find_path between any cell of one node and any cell of the other.
    rng = random.Random(seed)
    blocked = [(ix, iy) for ix in range(8) for iy in range(8) if rng.random() < 0.2]
    grid = grid_with_blocked(blocked, size=8)
    free = [grid.cell_id(ix, iy) for ix in range(8) for iy in range(8) if grid.is_free(ix, iy)]
    picks = rng.sample(free, 7)
    home, groups = picks[0], [tuple(sorted(picks[1:3])), tuple(sorted(picks[3:4])), tuple(sorted(picks[4:7]))]
    graph = GridGraph(grid)
    table = build_cost_table(graph, home, tuple(Approach(f"i{k}", g) for k, g in enumerate(groups)))

    nodes = [(home,)] + groups
    for i, a_cells in enumerate(nodes):
        for j, b_cells in enumerate(nodes):
            if i == j:
                continue
            best = math.inf
            for a in a_cells:
                path = find_path(graph, a, list(b_cells))
                if path is not None:
                    best = min(best, path.cost_m)
            assert table.metres[i, j] == pytest.approx(best)


def test_table_is_symmetric_on_random_map():
    rng = random.Random(7)
    blocked = [(ix, iy) for ix in range(10) for iy in range(10) if rng.random() < 0.2]
    grid = grid_with_blocked(blocked, size=10)
    free = [grid.cell_id(ix, iy) for ix in range(10) for iy in range(10) if grid.is_free(ix, iy)]
    picks = rng.sample(free, 9)
    approaches = tuple(Approach(f"i{k}", tuple(sorted(picks[1 + 2 * k: 3 + 2 * k]))) for k in range(4))
    table = build_cost_table(GridGraph(grid), picks[0], approaches)
    np.testing.assert_allclose(table.metres, table.metres.T)
    assert np.all(np.diag(table.metres) == 0)


def test_example_map_table():
    cfg = load_config(REPO_ROOT / "config" / "default.yaml")
    world = load_world(REPO_ROOT / "maps" / "example.yaml")
    grid = build_grid(cfg, world)
    approaches, skipped = plan_approaches(grid, cfg, world.items)
    home = grid.cell_id(*grid.world_to_cell(world.home.x_m, world.home.y_m))
    table = build_cost_table(GridGraph(grid), home, approaches)
    assert isinstance(table, CostTable)
    assert table.node_ids == (HOME, "can-1", "bottle-1")
    assert np.all(np.isfinite(table.metres))
    # Lower bound: you can't beat the straight line from home to the item, minus the farthest approach cell distance (0.89 m),
    # minus half a cell diagonal because home is snapped to a cell centre.
    for k, it in enumerate(world.items, start=1):
        straight = math.hypot(it.x_m - world.home.x_m, it.y_m - world.home.y_m)
        assert table.metres[0, k] >= straight - 0.89 - 0.18
