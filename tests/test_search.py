"""Tests for walle_planner.search: the grid graph, Dijkstra, and paths.

Maps are 5 x 5 (or 15 x 15) with 1 m cells. A blocked cell is drawn as a 1 x 1
square obstacle over it with a tiny inflation (0.01 m), so exactly the listed
cells are blocked. Straight moves cost 1, diagonal moves cost sqrt(2) (~1.414).
"""

import heapq
import math
import random

import numpy as np
import pytest

from walle_planner.grid import Grid
from walle_planner.search import (
    GridGraph,
    GridPath,
    SearchError,
    distances_from,
    find_path,
    reconstruct,
)
from walle_planner.world import PolygonObstacle

SQRT2 = math.sqrt(2.0)


def grid_with_blocked(blocked=(), size=5) -> Grid:
    """A size x size grid of 1 m cells where exactly the (ix, iy) cells in `blocked` are blocked."""
    squares = tuple(
        PolygonObstacle(id=f"c{ix}_{iy}", points_m=((ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)))
        for ix, iy in blocked
    )
    return Grid(
        width_m=float(size),
        height_m=float(size),
        cell_m=1.0,
        boundary_is_obstacle=False,
        inflation_radius_m=0.01,
        obstacles=squares,
    )


def cell(grid: Grid, ix: int, iy: int) -> int:
    return grid.cell_id(ix, iy)


def assert_valid_path(grid: Grid, path: GridPath) -> None:
    """Every cell free, every step a legal move with no corner cutting, and cost_m = sum of step lengths."""
    total = 0.0
    for a, b in zip(path.cells, path.cells[1:]):
        (ax, ay), (bx, by) = grid.cell_from_id(a), grid.cell_from_id(b)
        dx, dy = bx - ax, by - ay
        assert grid.is_free(ax, ay) and grid.is_free(bx, by)
        assert max(abs(dx), abs(dy)) == 1, f"{(ax, ay)} -> {(bx, by)} is not a single move"
        if dx and dy:
            assert grid.is_free(ax + dx, ay) and grid.is_free(ax, ay + dy), "corner cut"
            total += SQRT2 * grid.cell_m
        else:
            total += grid.cell_m
    assert path.cost_m == pytest.approx(total)


# --- the graph -----------------------------------------------------------------


def test_open_3_by_3_has_20_moves_each_way():
    # East moves: 2 per row x 3 rows = 6. North: 6. Diagonals: 4 blocks x 2 = 8. Total 20, stored both ways.
    graph = GridGraph(grid_with_blocked(size=3))
    assert graph.matrix.nnz == 40


def test_matrix_is_symmetric():
    graph = GridGraph(grid_with_blocked([(1, 1), (3, 2)]))
    difference = graph.matrix - graph.matrix.T
    assert abs(difference).max() == 0


def test_blocked_cell_has_no_edges():
    grid = grid_with_blocked([(2, 2)])
    graph = GridGraph(grid)
    blocked = cell(grid, 2, 2)
    assert graph.matrix[blocked].nnz == 0
    assert graph.matrix[:, blocked].nnz == 0


def test_one_by_one_grid_builds():
    graph = GridGraph(grid_with_blocked(size=1))
    assert graph.matrix.shape == (1, 1)
    assert graph.matrix.nnz == 0


# --- find_path: hand-computed costs ------------------------------------------


@pytest.mark.parametrize(
    "goal, cost",
    [
        ((4, 0), 4.0),
        ((0, 4), 4.0),
        ((4, 4), 4 * SQRT2),
        ((4, 2), 2 * SQRT2 + 2),
        ((1, 3), SQRT2 + 2),
    ],
)
def test_open_grid_costs(goal, cost):
    grid = grid_with_blocked()
    path = find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, *goal)])
    assert path.cost_m == pytest.approx(cost)
    assert path.start == cell(grid, 0, 0)
    assert path.goal == cell(grid, *goal)
    assert_valid_path(grid, path)


def test_wall_with_one_gap():
    # Column 2 is blocked except (2, 4). Diagonals into (2, 4) would cut the corner of (2, 3),
    # so the path must step straight through: (0,0) -> (1,4) costs sqrt2 + 3, then (1,4) -> (2,4) -> (3,4)
    # costs 2, then (3,4) -> (4,0) costs sqrt2 + 3. Total 2*sqrt2 + 8 = 10.83.
    # (Allowing corner cutting would give 4*sqrt2 + 4 = 9.66.)
    grid = grid_with_blocked([(2, 0), (2, 1), (2, 2), (2, 3)])
    path = find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 4, 0)])
    assert path.cost_m == pytest.approx(2 * SQRT2 + 8)
    assert cell(grid, 2, 4) in path.cells
    assert_valid_path(grid, path)


def test_no_corner_cutting_past_one_blocked_cell():
    # (0,0) -> (1,1) diagonally would clip blocked (1,0): it must go via (0,1) for cost 2.
    grid = grid_with_blocked([(1, 0)])
    path = find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 1, 1)])
    assert path.cost_m == pytest.approx(2.0)
    assert path.cells == (cell(grid, 0, 0), cell(grid, 0, 1), cell(grid, 1, 1))


def test_diagonal_gap_between_two_blocked_cells_is_closed():
    # (1,0) and (0,1) blocked: (0,0) is sealed in, even though (1,1) touches it diagonally.
    grid = grid_with_blocked([(1, 0), (0, 1)])
    assert find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 1, 1)]) is None


def test_full_wall_means_no_path():
    grid = grid_with_blocked([(2, iy) for iy in range(5)])
    assert find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 4, 0)]) is None


def test_start_equals_goal():
    grid = grid_with_blocked()
    start = cell(grid, 3, 3)
    assert find_path(GridGraph(grid), start, [start]) == GridPath(cells=(start,), cost_m=0.0)


def test_start_among_several_goals_costs_zero():
    grid = grid_with_blocked()
    start = cell(grid, 3, 3)
    assert find_path(GridGraph(grid), start, [cell(grid, 0, 0), start]).cost_m == 0.0


def test_nearest_of_several_goals():
    grid = grid_with_blocked()
    goals = [cell(grid, 4, 4), cell(grid, 0, 3), cell(grid, 4, 0)]  # costs 4*sqrt2, 3, 4
    path = find_path(GridGraph(grid), cell(grid, 0, 0), goals)
    assert path.goal == cell(grid, 0, 3)
    assert path.cost_m == pytest.approx(3.0)


def test_tie_goes_to_lowest_cell_id():
    grid = grid_with_blocked()
    west, east = cell(grid, 0, 2), cell(grid, 4, 2)  # both 2 from the centre; ids 10 and 14
    path = find_path(GridGraph(grid), cell(grid, 2, 2), [east, west])
    assert path.goal == west


def test_blocked_goal_is_unreachable():
    grid = grid_with_blocked([(4, 4)])
    assert find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 4, 4)]) is None


def test_blocked_goal_ignored_when_another_is_reachable():
    grid = grid_with_blocked([(1, 0)])
    path = find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 1, 0), cell(grid, 0, 4)])
    assert path.goal == cell(grid, 0, 4)


# --- find_path: refusals -------------------------------------------------------


def test_blocked_start_rejected():
    grid = grid_with_blocked([(0, 0)])
    with pytest.raises(SearchError, match=r"start cell \(0, 0\) is blocked"):
        find_path(GridGraph(grid), cell(grid, 0, 0), [cell(grid, 4, 4)])


@pytest.mark.parametrize("start", [-1, 25])
def test_start_outside_grid_rejected(start):
    grid = grid_with_blocked()
    with pytest.raises(SearchError, match="outside the grid"):
        find_path(GridGraph(grid), start, [0])


@pytest.mark.parametrize("goals", [[], [25], [0, -3]])
def test_bad_goals_rejected(goals):
    grid = grid_with_blocked()
    with pytest.raises(SearchError):
        find_path(GridGraph(grid), 0, goals)


@pytest.mark.parametrize("goals", [[1.0], ["3"], [True]])
def test_non_integer_goals_rejected(goals):
    grid = grid_with_blocked()
    with pytest.raises(SearchError, match="integer"):
        find_path(GridGraph(grid), 0, goals)


def test_stale_graph_rejected_after_grid_changes():
    grid = grid_with_blocked()
    graph = GridGraph(grid)
    assert graph.is_current()
    grid.add_blocked_disk(2.5, 2.5, 0.4, "unmapped-1")
    assert not graph.is_current()
    with pytest.raises(SearchError, match="build a new GridGraph"):
        find_path(graph, 0, [24])
    with pytest.raises(SearchError, match="build a new GridGraph"):
        distances_from(graph, [0])


def test_replanning_after_a_runtime_obstacle():
    # A disk on the straight line (0,2) -> (4,2) forces a detour; the new graph finds it.
    grid = grid_with_blocked()
    start, goal = cell(grid, 0, 2), cell(grid, 4, 2)
    assert find_path(GridGraph(grid), start, [goal]).cost_m == pytest.approx(4.0)
    grid.add_blocked_disk(2.5, 2.5, 0.4, "unmapped-1")  # blocks only (2, 2) at this inflation
    detour = find_path(GridGraph(grid), start, [goal])
    assert cell(grid, 2, 2) not in detour.cells
    # Best detour: (0,2) -> (1,3) diagonal, (2,3), (3,3) straight, (3,3) -> (4,2) diagonal = 2*sqrt2 + 2.
    # Going (1,2) -> (2,3) would cut the corner of the blocked (2,2).
    assert detour.cost_m == pytest.approx(2 * SQRT2 + 2)
    assert_valid_path(grid, detour)


# --- distances_from and reconstruct -------------------------------------------


def test_multi_source_distance_is_from_the_nearest_source():
    grid = grid_with_blocked()
    a, b = cell(grid, 0, 0), cell(grid, 4, 4)
    distance_m, predecessor, source = distances_from(GridGraph(grid), [a, b])
    assert distance_m[a] == 0.0 and distance_m[b] == 0.0
    assert distance_m[cell(grid, 1, 0)] == pytest.approx(1.0)
    assert source[cell(grid, 1, 0)] == a
    assert distance_m[cell(grid, 4, 3)] == pytest.approx(1.0)
    assert source[cell(grid, 4, 3)] == b
    assert distance_m[cell(grid, 2, 2)] == pytest.approx(2 * SQRT2)


def test_reconstruct_starts_at_the_source():
    grid = grid_with_blocked()
    a, b = cell(grid, 0, 0), cell(grid, 4, 4)
    _, predecessor, source = distances_from(GridGraph(grid), [a, b])
    target = cell(grid, 4, 2)
    cells = reconstruct(predecessor, target)
    assert cells[0] == source[target] == b
    assert cells[-1] == target


def test_reconstruct_of_a_source_is_just_the_source():
    grid = grid_with_blocked()
    _, predecessor, _ = distances_from(GridGraph(grid), [7])
    assert reconstruct(predecessor, 7) == (7,)


def test_unreachable_cell_has_infinite_distance():
    grid = grid_with_blocked([(2, iy) for iy in range(5)])
    distance_m, _, source = distances_from(GridGraph(grid), [cell(grid, 0, 0)])
    assert math.isinf(distance_m[cell(grid, 4, 0)])
    assert source[cell(grid, 4, 0)] == -9999


def test_blocked_source_rejected():
    grid = grid_with_blocked([(0, 0)])
    with pytest.raises(SearchError, match="source cell"):
        distances_from(GridGraph(grid), [cell(grid, 0, 0)])


# --- cross-check against an independent Dijkstra -----------------------------


def reference_cost(grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> float:
    """Plain heapq Dijkstra over (ix, iy) with the same move rules, written separately from search.py."""
    best = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, (ix, iy) = heapq.heappop(queue)
        if (ix, iy) == goal:
            return cost
        if cost > best[(ix, iy)]:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0 or not grid.is_free(ix + dx, iy + dy):
                    continue
                if dx and dy and not (grid.is_free(ix + dx, iy) and grid.is_free(ix, iy + dy)):
                    continue
                step = grid.cell_m * (SQRT2 if dx and dy else 1.0)
                nxt = (ix + dx, iy + dy)
                if cost + step < best.get(nxt, math.inf):
                    best[nxt] = cost + step
                    heapq.heappush(queue, (cost + step, nxt))
    return math.inf


@pytest.mark.parametrize("seed", range(10))
def test_matches_reference_dijkstra_on_random_maps(seed):
    rng = random.Random(seed)
    blocked = [(ix, iy) for ix in range(15) for iy in range(15) if rng.random() < 0.3]
    grid = grid_with_blocked(blocked, size=15)
    graph = GridGraph(grid)
    free_cells = [(ix, iy) for ix in range(15) for iy in range(15) if grid.is_free(ix, iy)]
    for _ in range(5):
        start, goal = rng.sample(free_cells, 2)
        path = find_path(graph, cell(grid, *start), [cell(grid, *goal)])
        expected = reference_cost(grid, start, goal)
        if math.isinf(expected):
            assert path is None
        else:
            assert path.cost_m == pytest.approx(expected)
            assert_valid_path(grid, path)
