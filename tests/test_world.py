"""Tests for walle_planner.world: loading and validating the litter map.

world.py checks the map's *form* (types, keys, numbers, ids, polygon area).
Whether an item is collectable is the planner's job, so values such as a
negative coordinate or a heavy item are accepted here on purpose.
"""

import dataclasses
import re
from pathlib import Path

import pytest
import yaml

from walle_planner.world import (
    CircleObstacle,
    Home,
    Item,
    MapError,
    PolygonObstacle,
    World,
    _polygon_area,
    load_world,
    world_from_dict,
)

EXAMPLE_MAP = Path(__file__).resolve().parents[1] / "maps" / "example.yaml"

# Values that are never a valid number.
NOT_NUMBERS = [True, "2.0", None, float("nan"), float("inf")]
# Values that are never a valid positive number (radius, weight).
NOT_POSITIVE = [0, -1.0, *NOT_NUMBERS]
# Values that are never a valid id.
BAD_IDS = ["", "   ", 7, None, True]

BENCH = [[20.0, 20.0], [22.0, 20.0], [22.0, 21.0], [20.0, 21.0]]


@pytest.fixture
def raw() -> dict:
    """A fresh, editable copy of maps/example.yaml as a plain dict (new copy for every test)."""
    with EXAMPLE_MAP.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_pattern(path: str) -> str:
    """Regex that matches the literal location text, e.g. 'items[1].weight_kg'."""
    return re.escape(path)


def polygon_map(raw: dict, points) -> dict:
    """Replace the example's obstacles with a single polygon using `points`."""
    raw["obstacles"] = [{"id": "poly-1", "type": "polygon", "points_m": points}]
    return raw


# --------------------------------------------------------------------------
# Loading the example map
# --------------------------------------------------------------------------

def test_example_map_loads():
    world = load_world(EXAMPLE_MAP)

    assert world.home == Home(x_m=2.0, y_m=2.0)
    assert [o.id for o in world.obstacles] == ["tree-1", "bench-1"]
    assert [i.id for i in world.items] == ["can-1", "bottle-1"]


def test_example_obstacles_have_the_right_types_and_values():
    world = load_world(EXAMPLE_MAP)
    tree, bench = world.obstacles

    assert tree == CircleObstacle(id="tree-1", x_m=10.0, y_m=10.0, radius_m=0.8)
    assert isinstance(bench, PolygonObstacle)
    assert bench.points_m == ((20.0, 20.0), (22.0, 20.0), (22.0, 21.0), (20.0, 21.0))


def test_example_items_have_the_right_values():
    world = load_world(EXAMPLE_MAP)

    assert world.items[0] == Item(id="can-1", x_m=5.0, y_m=8.0, weight_kg=0.015, radius_m=0.04)


def test_load_world_accepts_string_path():
    world = load_world(str(EXAMPLE_MAP))

    assert len(world.items) == 2


def test_numbers_come_back_as_floats(raw):
    world = world_from_dict(raw)   # tree-1 has x_m: 10 (an int) in the YAML

    assert isinstance(world.obstacles[0].x_m, float)


# --------------------------------------------------------------------------
# Immutability: frozen dataclasses holding tuples, not lists
# --------------------------------------------------------------------------

def test_world_is_frozen(raw):
    world = world_from_dict(raw)

    with pytest.raises(dataclasses.FrozenInstanceError):
        world.home = Home(x_m=0.0, y_m=0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        world.items[0].weight_kg = 99.0


def test_collections_are_tuples(raw):
    world = world_from_dict(raw)

    assert isinstance(world.obstacles, tuple)
    assert isinstance(world.items, tuple)
    assert isinstance(world.obstacles[1].points_m, tuple)
    assert all(isinstance(p, tuple) for p in world.obstacles[1].points_m)
    with pytest.raises(AttributeError):
        world.items.append(None)


# --------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_top_level", [None, [1, 2], "map", 42])
def test_top_level_must_be_a_mapping(bad_top_level):
    with pytest.raises(MapError, match="map must be a mapping"):
        world_from_dict(bad_top_level)


@pytest.mark.parametrize("key", ["frame", "home", "obstacles", "items"])
def test_missing_top_level_key_is_named(raw, key):
    del raw[key]

    with pytest.raises(MapError, match=path_pattern(f"map is missing key(s): {key}")):
        world_from_dict(raw)


def test_unknown_top_level_key_is_named(raw):
    raw["itemz"] = []

    with pytest.raises(MapError, match=path_pattern("map has unknown key(s): itemz")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_frame", ["wgs84", "LOCAL_EN", "local-en", None, 0])
def test_frame_must_be_local_en(raw, bad_frame):
    raw["frame"] = bad_frame

    with pytest.raises(MapError, match="frame must be 'local_en'"):
        world_from_dict(raw)


@pytest.mark.parametrize("key", ["obstacles", "items"])
@pytest.mark.parametrize("bad_list", [None, {}, "a", 3])
def test_obstacles_and_items_must_be_lists(raw, key, bad_list):
    raw[key] = bad_list

    with pytest.raises(MapError, match=path_pattern(f"{key} must be a list (use [] for none)")):
        world_from_dict(raw)


def test_empty_obstacles_and_items_are_allowed(raw):
    raw["obstacles"] = []
    raw["items"] = []

    world = world_from_dict(raw)

    assert world.obstacles == ()
    assert world.items == ()


# --------------------------------------------------------------------------
# Home
# --------------------------------------------------------------------------

@pytest.mark.parametrize("x, y", [(0, 0), (-3.5, 4.0), (100.0, -1.0)])
def test_home_accepts_zero_and_negative_coordinates(raw, x, y):
    raw["home"] = {"x_m": x, "y_m": y}

    world = world_from_dict(raw)

    assert world.home == Home(x_m=float(x), y_m=float(y))


@pytest.mark.parametrize("bad_value", NOT_NUMBERS)
def test_home_rejects_non_numbers(raw, bad_value):
    raw["home"]["x_m"] = bad_value

    with pytest.raises(MapError, match=path_pattern("home.x_m")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_home", [None, [2.0, 2.0], "home"])
def test_home_must_be_a_mapping(raw, bad_home):
    raw["home"] = bad_home

    with pytest.raises(MapError, match="home must be a mapping"):
        world_from_dict(raw)


def test_home_missing_and_unknown_keys(raw):
    raw["home"] = {"x_m": 1.0, "z_m": 0.0}

    with pytest.raises(MapError, match=path_pattern("home is missing key(s): y_m")):
        world_from_dict(raw)


# --------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_entry", [None, 5, "can", [1, 2]])
def test_item_entry_must_be_a_mapping(raw, bad_entry):
    raw["items"][1] = bad_entry

    with pytest.raises(MapError, match=path_pattern("items[1] must be a mapping")):
        world_from_dict(raw)


def test_item_typo_key_reports_missing_key(raw):
    raw["items"][1]["weight"] = raw["items"][1].pop("weight_kg")

    with pytest.raises(MapError, match=path_pattern("items[1] is missing key(s): weight_kg")):
        world_from_dict(raw)


def test_item_extra_key_is_rejected(raw):
    raw["items"][0]["colour"] = "red"

    with pytest.raises(MapError, match=path_pattern("items[0] has unknown key(s): colour")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_item_id_must_be_non_empty_string(raw, bad_id):
    raw["items"][0]["id"] = bad_id

    with pytest.raises(MapError, match=path_pattern("items[0].id must be a non-empty string")):
        world_from_dict(raw)


@pytest.mark.parametrize("key", ["x_m", "y_m"])
@pytest.mark.parametrize("bad_value", NOT_NUMBERS)
def test_item_coordinates_reject_non_numbers(raw, key, bad_value):
    raw["items"][1][key] = bad_value

    with pytest.raises(MapError, match=path_pattern(f"items[1].{key}")):
        world_from_dict(raw)


def test_item_coordinates_may_be_outside_the_map(raw):
    raw["items"][0]["x_m"] = -5.0      # outside the map: the planner skips it, world.py allows it
    raw["items"][0]["y_m"] = 500.0

    world = world_from_dict(raw)

    assert (world.items[0].x_m, world.items[0].y_m) == (-5.0, 500.0)


@pytest.mark.parametrize("key", ["weight_kg", "radius_m"])
@pytest.mark.parametrize("bad_value", NOT_POSITIVE)
def test_item_weight_and_radius_must_be_positive(raw, key, bad_value):
    raw["items"][1][key] = bad_value

    with pytest.raises(MapError, match=path_pattern(f"items[1].{key}")):
        world_from_dict(raw)


def test_heavy_item_is_accepted_here(raw):
    raw["items"][0]["weight_kg"] = 25.0   # over the payload limit: the planner's job, not world.py's

    world = world_from_dict(raw)

    assert world.items[0].weight_kg == 25.0


def test_duplicate_item_id_is_rejected(raw):
    raw["items"].append(dict(raw["items"][0]))

    with pytest.raises(MapError, match=path_pattern("duplicate item id 'can-1' at items[2]")):
        world_from_dict(raw)


def test_item_may_share_id_with_obstacle(raw):
    raw["items"][0]["id"] = "tree-1"

    world = world_from_dict(raw)

    assert world.items[0].id == world.obstacles[0].id == "tree-1"


def test_item_order_is_preserved(raw):
    raw["items"].reverse()

    world = world_from_dict(raw)

    assert [i.id for i in world.items] == ["bottle-1", "can-1"]


# --------------------------------------------------------------------------
# Obstacles: shared rules and type dispatch
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad_entry", [None, 5, "tree", [1, 2]])
def test_obstacle_entry_must_be_a_mapping(raw, bad_entry):
    raw["obstacles"][0] = bad_entry

    with pytest.raises(MapError, match=path_pattern("obstacles[0] must be a mapping")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_type", ["square", "Circle", "POLYGON", "", None, 1])
def test_obstacle_type_must_be_circle_or_polygon(raw, bad_type):
    raw["obstacles"][0]["type"] = bad_type

    with pytest.raises(MapError, match=path_pattern("obstacles[0].type must be 'circle' or 'polygon'")):
        world_from_dict(raw)


def test_obstacle_without_type_is_rejected(raw):
    del raw["obstacles"][0]["type"]

    with pytest.raises(MapError, match=path_pattern("obstacles[0].type must be 'circle' or 'polygon', got None")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_id", BAD_IDS)
@pytest.mark.parametrize("index", [0, 1])   # 0 = circle, 1 = polygon
def test_obstacle_id_must_be_non_empty_string(raw, bad_id, index):
    raw["obstacles"][index]["id"] = bad_id

    with pytest.raises(MapError, match=path_pattern(f"obstacles[{index}].id must be a non-empty string")):
        world_from_dict(raw)


def test_duplicate_obstacle_id_is_rejected(raw):
    raw["obstacles"][1]["id"] = "tree-1"

    with pytest.raises(MapError, match=path_pattern("duplicate obstacle id 'tree-1' at obstacles[1]")):
        world_from_dict(raw)


# --------------------------------------------------------------------------
# Circle obstacles
# --------------------------------------------------------------------------

def test_circle_missing_radius_is_named(raw):
    del raw["obstacles"][0]["radius_m"]

    with pytest.raises(MapError, match=path_pattern("obstacles[0] is missing key(s): radius_m")):
        world_from_dict(raw)


def test_circle_with_polygon_key_is_rejected(raw):
    raw["obstacles"][0]["points_m"] = BENCH

    with pytest.raises(MapError, match=path_pattern("obstacles[0] has unknown key(s): points_m")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_value", NOT_POSITIVE)
def test_circle_radius_must_be_positive(raw, bad_value):
    raw["obstacles"][0]["radius_m"] = bad_value

    with pytest.raises(MapError, match=path_pattern("obstacles[0].radius_m")):
        world_from_dict(raw)


@pytest.mark.parametrize("key", ["x_m", "y_m"])
@pytest.mark.parametrize("bad_value", NOT_NUMBERS)
def test_circle_centre_rejects_non_numbers(raw, key, bad_value):
    raw["obstacles"][0][key] = bad_value

    with pytest.raises(MapError, match=path_pattern(f"obstacles[0].{key}")):
        world_from_dict(raw)


# --------------------------------------------------------------------------
# Polygon obstacles
# --------------------------------------------------------------------------

def test_polygon_with_circle_keys_is_rejected(raw):
    raw["obstacles"][1]["radius_m"] = 1.0

    with pytest.raises(MapError, match=path_pattern("obstacles[1] has unknown key(s): radius_m")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_points", [None, "square", 5, [], [[0, 0]], [[0, 0], [1, 0]]])
def test_polygon_needs_a_list_of_at_least_three_points(raw, bad_points):
    polygon_map(raw, bad_points)

    with pytest.raises(MapError, match=path_pattern("obstacles[0].points_m must be a list of at least 3 points")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_point", [5, [1.0], [1.0, 2.0, 3.0], "xy", None])
def test_polygon_point_must_be_a_pair(raw, bad_point):
    polygon_map(raw, [[0.0, 0.0], [1.0, 0.0], bad_point])

    with pytest.raises(MapError, match=path_pattern("obstacles[0].points_m[2] must be a pair [x, y]")):
        world_from_dict(raw)


@pytest.mark.parametrize("bad_value", NOT_NUMBERS)
def test_polygon_point_coordinates_must_be_numbers(raw, bad_value):
    polygon_map(raw, [[0.0, 0.0], [1.0, bad_value], [0.0, 1.0]])

    with pytest.raises(MapError, match=path_pattern("obstacles[0].points_m[1][1]")):
        world_from_dict(raw)


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0], [1, 1], [2, 2]],              # all on one line
        [[1, 1], [1, 1], [1, 1]],              # the same point three times
        [[0, 0], [1, 1e-12], [2, 0]],          # almost a line: area 1e-12 m^2
    ],
)
def test_polygon_with_no_area_is_rejected(raw, points):
    polygon_map(raw, points)

    with pytest.raises(MapError, match=path_pattern("obstacles[0].points_m encloses zero area")):
        world_from_dict(raw)


def test_polygon_points_listed_clockwise_are_accepted(raw):
    polygon_map(raw, list(reversed(BENCH)))

    world = world_from_dict(raw)

    assert len(world.obstacles[0].points_m) == 4


def test_polygon_points_given_as_tuples_are_accepted(raw):
    polygon_map(raw, ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0)))   # e.g. built in Python by an adapter

    world = world_from_dict(raw)

    assert world.obstacles[0].points_m == ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0))


def test_polygon_keeps_every_point(raw):
    world = world_from_dict(raw)   # guards against only the last point being saved

    assert world.obstacles[1].points_m == tuple(tuple(p) for p in BENCH)


# --------------------------------------------------------------------------
# _polygon_area (shoelace formula), hand-checked values
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "points, expected_area",
    [
        (((20, 20), (22, 20), (22, 21), (20, 21)), 2.0),   # 2 x 1 rectangle
        (((20, 20), (20, 21), (22, 21), (22, 20)), 2.0),   # same, clockwise
        (((0, 0), (3, 0), (0, 4)), 6.0),                   # 1/2 * 3 * 4
        (((0, 0), (4, 0), (4, 4), (2, 2), (0, 4)), 12.0),  # concave: 16 square minus a 4 notch
        (((0, 0), (1, 1), (2, 2)), 0.0),                   # collinear
    ],
)
def test_polygon_area_matches_hand_calculation(points, expected_area):
    assert _polygon_area(points) == pytest.approx(expected_area)


# --------------------------------------------------------------------------
# load_world: file problems
# --------------------------------------------------------------------------

def test_load_world_missing_file(tmp_path):
    with pytest.raises(MapError, match="cannot read map file"):
        load_world(tmp_path / "does_not_exist.yaml")


def test_load_world_directory_instead_of_file(tmp_path):
    with pytest.raises(MapError, match="cannot read map file"):
        load_world(tmp_path)


def test_load_world_invalid_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("items: [1, 2\n", encoding="utf-8")

    with pytest.raises(MapError, match="invalid YAML"):
        load_world(bad)


def test_load_world_empty_file(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")

    with pytest.raises(MapError, match="map must be a mapping"):
        load_world(empty)


def test_load_world_round_trip_of_edited_copy(tmp_path, raw):
    raw["items"][0]["weight_kg"] = 0.3
    edited = tmp_path / "edited.yaml"
    edited.write_text(yaml.safe_dump(raw), encoding="utf-8")

    world = load_world(edited)

    assert world.items[0].weight_kg == 0.3
    assert isinstance(world, World)
