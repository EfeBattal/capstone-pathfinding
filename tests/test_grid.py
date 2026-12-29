"""Tests for walle_planner.grid: cells, clearance, inflation, and runtime obstacles.

Most tests use a 5 x 5 m map with 1 m cells, so every expected number can be
worked out by hand. Cell (ix, iy) has its centre at (ix + 0.5, iy + 0.5).
"""

import math
from pathlib import Path

import numpy as np
import pytest

from walle_planner.config import ConfigError, load_config
from walle_planner.grid import Grid, build_grid, item_disk_radius, obstacle_distance
from walle_planner.world import CircleObstacle, PolygonObstacle, load_world

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
EXAMPLE_MAP = REPO_ROOT / "maps" / "example.yaml"

CENTRE_DISK = CircleObstacle(id="disk", x_m=2.5, y_m=2.5, radius_m=0.5)
SQUARE = PolygonObstacle(id="square", points_m=((1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)))
# An L shape: the 2 x 2 square [0,2] x [0,2] with its top-right 1 x 1 corner cut out.
L_SHAPE = PolygonObstacle(
    id="L", points_m=((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0))
)


def small_grid(obstacles=(), inflation=0.0, boundary=False) -> Grid:
    return Grid(
        width_m=5.0,
        height_m=5.0,
        cell_m=1.0,
        boundary_is_obstacle=boundary,
        inflation_radius_m=inflation,
        obstacles=obstacles,
    )


# --- size and coordinates --------------------------------------------------


def test_default_config_gives_200_by_200():
    grid = build_grid(load_config(DEFAULT_CONFIG), load_world(EXAMPLE_MAP))
    assert (grid.nx, grid.ny) == (200, 200)
    assert grid.shape == (200, 200)
    assert grid.free.shape == grid.clearance_m.shape == (200, 200)
    assert grid.cell_count == 40_000


def test_rectangular_map_shape_is_rows_by_columns():
    grid = Grid(10.0, 4.0, 0.5, False, 0.0)
    assert (grid.nx, grid.ny) == (20, 8)
    assert grid.shape == (8, 20)  # arrays are [iy, ix]


@pytest.mark.parametrize("width, cell", [(5.1, 1.0), (50.0, 0.3), (0.2, 0.25)])
def test_side_must_be_whole_number_of_cells(width, cell):
    with pytest.raises(ConfigError, match=r"grid\.width_m .* whole number"):
        Grid(width, 5.0, cell, False, 0.0)


@pytest.mark.parametrize("cell", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_cell_size_rejected(cell):
    with pytest.raises(ValueError, match="cell_m"):
        Grid(5.0, 5.0, cell, False, 0.0)


@pytest.mark.parametrize("inflation", [-0.1, float("nan"), float("inf")])
def test_bad_inflation_rejected(inflation):
    with pytest.raises(ValueError, match="inflation_radius_m"):
        Grid(5.0, 5.0, 1.0, False, inflation)


@pytest.mark.parametrize(
    "point, cell",
    [
        ((0.0, 0.0), (0, 0)),
        ((0.99, 0.99), (0, 0)),
        ((1.0, 0.0), (1, 0)),  # a point on a cell edge belongs to the cell east / north of it
        ((4.99, 2.5), (4, 2)),
        ((5.0, 5.0), (5, 5)),  # on the far edge: outside the grid
        ((-0.01, 2.0), (-1, 2)),  # floor, not truncation toward zero
    ],
)
def test_world_to_cell(point, cell):
    assert small_grid().world_to_cell(*point) == cell


def test_cell_to_world_is_cell_centre():
    grid = small_grid()
    assert grid.cell_to_world(0, 0) == (0.5, 0.5)
    assert grid.cell_to_world(4, 2) == (4.5, 2.5)


def test_world_to_cell_round_trip_on_default_grid():
    grid = build_grid(load_config(DEFAULT_CONFIG), load_world(EXAMPLE_MAP))
    for ix, iy in [(0, 0), (199, 199), (17, 150), (150, 17)]:
        assert grid.world_to_cell(*grid.cell_to_world(ix, iy)) == (ix, iy)


def test_in_bounds():
    grid = small_grid()
    assert grid.in_bounds(0, 0) and grid.in_bounds(4, 4)
    assert not grid.in_bounds(5, 0)
    assert not grid.in_bounds(0, 5)
    assert not grid.in_bounds(-1, 0)
    assert not grid.in_bounds(0, -1)


def test_cell_id_is_row_major():
    grid = small_grid()
    assert grid.cell_id(0, 0) == 0
    assert grid.cell_id(4, 0) == 4
    assert grid.cell_id(0, 1) == 5  # one row north = nx cells later
    assert grid.cell_id(3, 2) == 13
    for cell in range(grid.cell_count):
        assert grid.cell_id(*grid.cell_from_id(cell)) == cell


@pytest.mark.parametrize("ix, iy", [(5, 0), (0, 5), (-1, 0)])
def test_cell_id_outside_rejected(ix, iy):
    with pytest.raises(ValueError, match="outside"):
        small_grid().cell_id(ix, iy)


@pytest.mark.parametrize("cell", [-1, 25])
def test_cell_from_id_outside_rejected(cell):
    with pytest.raises(ValueError, match="outside"):
        small_grid().cell_from_id(cell)


# --- clearance ---------------------------------------------------------------


def test_empty_map_without_boundary_has_infinite_clearance():
    grid = small_grid()
    assert np.all(np.isinf(grid.clearance_m))
    assert grid.free.all()


def test_boundary_clearance_is_distance_to_nearest_edge():
    grid = small_grid(boundary=True)
    assert grid.clearance_m[0, 0] == pytest.approx(0.5)  # centre (0.5, 0.5)
    assert grid.clearance_m[2, 2] == pytest.approx(2.5)  # map centre
    assert grid.clearance_m[2, 4] == pytest.approx(0.5)  # centre (4.5, 2.5): 0.5 from the east edge
    assert grid.clearance_m[1, 3] == pytest.approx(1.5)  # centre (3.5, 1.5): 1.5 from the south and east edges


def test_circle_clearance_by_hand():
    grid = small_grid([CENTRE_DISK])
    assert grid.clearance_m[2, 2] == pytest.approx(-0.5)  # at the disk centre
    assert grid.clearance_m[2, 4] == pytest.approx(1.5)  # 2.0 from the centre, minus 0.5
    assert grid.clearance_m[0, 0] == pytest.approx(math.sqrt(8) - 0.5)  # 2.828 - 0.5


def test_square_clearance_by_hand():
    grid = small_grid([SQUARE])
    assert grid.clearance_m[1, 1] == pytest.approx(-0.5)  # centre (1.5, 1.5) is 0.5 inside
    assert grid.clearance_m[2, 4] == pytest.approx(1.5)  # (4.5, 2.5): 1.5 east of the x = 3 edge
    assert grid.clearance_m[4, 4] == pytest.approx(math.hypot(1.5, 1.5))  # nearest point is the corner (3, 3)
    assert grid.clearance_m[0, 0] == pytest.approx(math.hypot(0.5, 0.5))  # nearest point is the corner (1, 1)


def test_polygon_winding_does_not_matter():
    clockwise = PolygonObstacle(id="cw", points_m=tuple(reversed(SQUARE.points_m)))
    np.testing.assert_allclose(small_grid([clockwise]).clearance_m, small_grid([SQUARE]).clearance_m)


def test_concave_polygon_notch_is_outside():
    xs = np.array([0.5, 1.5, 0.5, 1.5])
    ys = np.array([0.5, 0.5, 1.5, 1.5])
    distance = obstacle_distance(L_SHAPE, xs, ys)
    # (0.5,0.5), (1.5,0.5), (0.5,1.5) are inside the L, 0.5 from the nearest edge.
    np.testing.assert_allclose(distance[:3], [-0.5, -0.5, -0.5])
    # (1.5, 1.5) is in the cut-out corner: outside, 0.5 from the inner edges x = 1 and y = 1.
    assert distance[3] == pytest.approx(0.5)


def test_point_on_polygon_edge_has_zero_clearance():
    assert obstacle_distance(SQUARE, np.array(3.0), np.array(2.0)) == pytest.approx(0.0)


def test_repeated_polygon_vertex_is_handled():
    repeated = PolygonObstacle(id="rep", points_m=((1.0, 1.0), (3.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)))
    np.testing.assert_allclose(small_grid([repeated]).clearance_m, small_grid([SQUARE]).clearance_m)


def test_clearance_is_the_nearest_of_several_obstacles():
    far_disk = CircleObstacle(id="far", x_m=4.5, y_m=4.5, radius_m=0.25)
    grid = small_grid([SQUARE, far_disk], boundary=True)
    # (4.5, 4.5) is inside the far disk by 0.25: that beats the edge (0.5) and the square (2.12).
    assert grid.clearance_m[4, 4] == pytest.approx(-0.25)


def test_clearance_at_takes_scalars_and_arrays():
    grid = small_grid([CENTRE_DISK])
    assert isinstance(grid.clearance_at(2.5, 4.0), float)
    assert grid.clearance_at(2.5, 4.0) == pytest.approx(1.0)
    np.testing.assert_allclose(grid.clearance_at(np.array([2.5, 2.5]), np.array([4.0, 2.5])), [1.0, -0.5])


def test_obstacle_distance_rejects_unknown_type():
    with pytest.raises(TypeError, match="unknown obstacle type"):
        obstacle_distance("not an obstacle", np.array(0.0), np.array(0.0))


# --- inflation ---------------------------------------------------------------


def test_disk_inflated_by_one_metre_blocks_the_3_by_3_block():
    # Blocked when (distance to the disk centre) - 0.5 < 1.0, i.e. centre distance < 1.5.
    # The 8 neighbours are 1.0 or 1.414 away (blocked); the next ring is >= 2.0 away (free).
    grid = small_grid([CENTRE_DISK], inflation=1.0)
    expected_blocked = np.zeros((5, 5), dtype=bool)
    expected_blocked[1:4, 1:4] = True
    np.testing.assert_array_equal(~grid.free, expected_blocked)


def test_cell_exactly_at_inflation_radius_is_free():
    # (4.5, 2.5) has clearance exactly 1.5 from the disk.
    grid = small_grid([CENTRE_DISK], inflation=1.5)
    assert grid.free[2, 4]
    assert not grid.free[2, 3]


def test_boundary_inflation_blocks_the_outer_ring():
    grid = small_grid(boundary=True, inflation=0.75)
    # Outer ring centres are 0.5 from an edge (blocked); the inner 3 x 3 are >= 1.5 (free).
    expected_free = np.zeros((5, 5), dtype=bool)
    expected_free[1:4, 1:4] = True
    np.testing.assert_array_equal(grid.free, expected_free)


def test_default_inflation_around_the_example_tree():
    cfg = load_config(DEFAULT_CONFIG)
    grid = build_grid(cfg, load_world(EXAMPLE_MAP))
    # tree-1: circle at (10, 10), r 0.8. A cell is blocked when its clearance is < 0.752 m.
    assert cfg.inflation_radius_m == pytest.approx(math.hypot(0.49, 0.35) + 0.15)  # 0.7522
    assert not grid.is_free(*grid.world_to_cell(10.0, 10.0))
    assert not grid.is_free(*grid.world_to_cell(11.4, 10.0))  # cell (45, 40), centre (11.375, 10.125): clearance 0.58
    assert grid.is_free(*grid.world_to_cell(11.7, 10.0))  # cell (46, 40), centre (11.625, 10.125): clearance 0.83
    # The boundary blocks robot centres within 0.752 m of an edge: cells 0-2 blocked, cell 3 (centre 0.875) free.
    assert not grid.free[100, 2]
    assert grid.free[100, 3]


def test_example_items_get_disks_from_build_grid():
    cfg = load_config(DEFAULT_CONFIG)
    grid = build_grid(cfg, load_world(EXAMPLE_MAP))
    assert set(grid.item_disks) == {"can-1", "bottle-1"}
    x, y, r = grid.item_disks["can-1"]
    assert (x, y) == (5.0, 8.0)
    assert r == pytest.approx(item_disk_radius(cfg, load_world(EXAMPLE_MAP).items[0]))
    assert r == pytest.approx(math.hypot(0.49, 0.35) + 0.04 + 0.05)  # 0.692
    assert not grid.is_free(*grid.world_to_cell(5.0, 8.0))  # the robot centre can't sit on the can
    assert grid.is_free(*grid.world_to_cell(5.0, 8.8))  # cell centre (5.125, 8.875): 0.884 m away


# --- item disks ----------------------------------------------------------------


def test_item_disk_blocks_cells_closer_than_its_radius():
    # Disk radius 1.2 at (2.5, 2.5): the centre cell (0.0) and its 4 straight neighbours (1.0) are
    # blocked; the diagonal neighbours (1.414) are not. Item disks are NOT grown by the inflation radius.
    grid = small_grid(inflation=1.0)
    assert grid.add_item_disk("can", 2.5, 2.5, 1.2) == 5
    expected_blocked = np.zeros((5, 5), dtype=bool)
    expected_blocked[2, 1:4] = True
    expected_blocked[1:4, 2] = True
    np.testing.assert_array_equal(~grid.free, expected_blocked)
    assert np.all(np.isinf(grid.clearance_m))  # item disks don't change obstacle clearance


def test_cell_exactly_at_item_disk_radius_is_free():
    grid = small_grid()
    grid.add_item_disk("can", 2.5, 2.5, 1.0)
    assert grid.free[2, 3]  # centre (3.5, 2.5): exactly 1.0 away
    assert not grid.free[2, 2]


def test_remove_item_disk_frees_its_cells():
    grid = small_grid()
    grid.add_item_disk("can", 2.5, 2.5, 1.2)
    assert grid.remove_item_disk("can") == 5
    assert grid.free.all()
    assert grid.item_disks == {}


def test_remove_item_disk_keeps_an_overlapping_item_and_obstacles():
    grid = small_grid([CircleObstacle(id="post", x_m=0.5, y_m=0.5, radius_m=0.2)], inflation=0.1)
    grid.add_item_disk("a", 2.5, 2.5, 1.2)
    grid.add_item_disk("b", 3.5, 2.5, 1.2)
    # (3, 2) is inside both disks; removing "a" must not free it, and the post's cell stays blocked.
    grid.remove_item_disk("a")
    assert not grid.free[2, 3]
    assert not grid.free[2, 2]
    assert grid.free[1, 2]  # (2.5, 1.5) is 1.414 from b: free now that a is gone
    assert not grid.free[0, 0]  # the post


def test_item_disks_bump_version():
    grid = small_grid()
    grid.add_item_disk("a", 1.0, 1.0, 0.5)
    grid.remove_item_disk("a")
    assert grid.version == 2


def test_blocked_disk_after_item_disk_keeps_both():
    grid = small_grid(inflation=0.4)
    grid.add_item_disk("can", 1.5, 2.5, 0.6)  # blocks (1, 2) only
    # Disk at (3.9, 2.5) r 0.2: cell (3, 2) (centre 3.5) is 0.2 from its edge, so it is blocked by the
    # 0.4 m inflation alone, not by the disk itself. Cell (4, 2) is exactly 0.4 away: free.
    assert grid.add_blocked_disk(3.9, 2.5, 0.2, "unmapped-1") == 1
    assert not grid.free[2, 1] and not grid.free[2, 3]
    grid.remove_item_disk("can")
    assert grid.free[2, 1]
    assert not grid.free[2, 3]  # the runtime obstacle and its inflation survive the item layer being rebuilt


def test_in_item_disk_with_ignore():
    grid = small_grid()
    grid.add_item_disk("a", 1.0, 1.0, 0.5)
    grid.add_item_disk("b", 4.0, 4.0, 0.5)
    assert grid.in_item_disk(1.1, 1.0) is True
    assert grid.in_item_disk(1.1, 1.0, ignore="a") is False
    assert grid.in_item_disk(2.5, 2.5) is False
    np.testing.assert_array_equal(grid.in_item_disk(np.array([1.0, 4.0, 2.5]), np.array([1.0, 4.0, 2.5]), ignore="b"),
                                  [True, False, False])


def test_item_disk_repeated_id_rejected():
    grid = small_grid()
    grid.add_item_disk("a", 1.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="already has a disk"):
        grid.add_item_disk("a", 2.0, 2.0, 0.5)


def test_remove_unknown_item_disk_rejected():
    with pytest.raises(KeyError, match="no item disk"):
        small_grid().remove_item_disk("ghost")


def test_windowed_item_disks_match_a_full_grid_recompute():
    # Add 30 random, overlapping disks (some hanging off the map), remove half of them in random order,
    # and compare every step with "free = obstacle-free and outside every remaining disk", computed from scratch.
    import random
    rng = random.Random(1)
    grid = Grid(20.0, 15.0, 0.25, True, 0.75, (CircleObstacle(id="t", x_m=8.0, y_m=7.0, radius_m=1.0),))
    disks = {}
    def expected():
        mask = grid.clearance_m >= grid.inflation_radius_m
        xs, ys = np.meshgrid((np.arange(grid.nx) + 0.5) * 0.25, (np.arange(grid.ny) + 0.5) * 0.25)
        for x, y, r in disks.values():
            mask = mask & ~(np.hypot(xs - x, ys - y) < r)
        return mask
    for k in range(30):
        disks[f"i{k}"] = (rng.uniform(-1, 21), rng.uniform(-1, 16), rng.uniform(0.3, 1.5))
        grid.add_item_disk(f"i{k}", *disks[f"i{k}"])
        np.testing.assert_array_equal(grid.free, expected())
    for k in rng.sample(range(30), 15):
        before = grid.free.copy()
        freed = grid.remove_item_disk(f"i{k}")
        del disks[f"i{k}"]
        np.testing.assert_array_equal(grid.free, expected())
        assert freed == int((grid.free & ~before).sum())


@pytest.mark.parametrize("x, y, r", [(float("nan"), 1.0, 0.5), (1.0, 1.0, 0.0), (True, 1.0, 0.5)])
def test_item_disk_bad_values_rejected(x, y, r):
    grid = small_grid()
    with pytest.raises(ValueError, match="item disk"):
        grid.add_item_disk("a", x, y, r)
    assert grid.item_disks == {} and grid.version == 0


def test_is_free_outside_the_grid_is_false():
    grid = small_grid()
    assert not grid.is_free(-1, 0)
    assert not grid.is_free(5, 5)


# --- runtime obstacles -------------------------------------------------------


def test_add_blocked_disk_blocks_the_same_cells_as_a_mapped_disk():
    added = small_grid(inflation=1.0)
    count = added.add_blocked_disk(2.5, 2.5, 0.5, "unmapped-1")
    mapped = small_grid([CENTRE_DISK], inflation=1.0)
    assert count == 9
    np.testing.assert_array_equal(added.free, mapped.free)
    np.testing.assert_allclose(added.clearance_m, mapped.clearance_m)
    assert added.obstacles[-1] == CircleObstacle(id="unmapped-1", x_m=2.5, y_m=2.5, radius_m=0.5)


def test_add_blocked_disk_counts_only_newly_blocked_cells():
    grid = small_grid([CENTRE_DISK], inflation=1.0)
    # A disk at (3.5, 2.5) r 0.5 grown by 1.0 blocks centre distance < 1.5: columns 2-4 of rows 1-3.
    # Columns 2-3 are already blocked by CENTRE_DISK; column 4 (3 cells) is new.
    assert grid.add_blocked_disk(3.5, 2.5, 0.5, "unmapped-1") == 3
    assert grid.add_blocked_disk(3.5, 2.5, 0.4, "unmapped-2") == 0  # fully covered already


def test_add_blocked_disk_bumps_version():
    grid = small_grid()
    assert grid.version == 0
    grid.add_blocked_disk(2.5, 2.5, 0.5, "a")
    grid.add_blocked_disk(0.5, 0.5, 0.1, "b")
    assert grid.version == 2


def test_add_blocked_disk_partly_outside_map():
    grid = small_grid()
    assert grid.add_blocked_disk(0.0, 0.0, 0.8, "corner") == 1  # only (0.5, 0.5) is within 0.8 of the corner


def test_add_blocked_disk_repeated_id_rejected():
    grid = small_grid([CENTRE_DISK])
    with pytest.raises(ValueError, match="already in the grid"):
        grid.add_blocked_disk(1.0, 1.0, 0.5, "disk")


@pytest.mark.parametrize(
    "x, y, r",
    [(float("nan"), 1.0, 0.5), (1.0, float("inf"), 0.5), ("1", 1.0, 0.5), (True, 1.0, 0.5), (1.0, 1.0, 0.0), (1.0, 1.0, -0.5)],
)
def test_add_blocked_disk_bad_values_rejected(x, y, r):
    grid = small_grid()
    with pytest.raises(ValueError, match="blocked disk"):
        grid.add_blocked_disk(x, y, r, "bad")
    assert grid.version == 0
    assert grid.obstacles == ()
