"""Tests for walle_planner.config: loading, validation rules, and derived values.

Every validation rule in config.py has at least one test here that tries to
break it. Hand-calculated expected values are written next to each assert.
"""

import dataclasses
import math
import re
from pathlib import Path

import pytest
import yaml

from walle_planner.config import ConfigError, config_from_dict, load_config

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "config" / "default.yaml"

# Values that must never be accepted where a positive number is expected.
BAD_NUMBERS = [0, -1.0, float("nan"), float("inf"), "1.0", True, None]

# Every field that must be a finite number > 0.
POSITIVE_NUMBER_FIELDS = [
    ("grid", "width_m"),
    ("grid", "height_m"),
    ("grid", "cell_m"),
    ("robot", "length_m"),
    ("robot", "width_m"),
    ("robot", "mass_kg"),
    ("arm", "axis_ahead_of_center_m"),
    ("arm", "reach_min_m"),
    ("arm", "reach_nominal_m"),
    ("arm", "reach_max_m"),
    ("arm", "sweep_radius_m"),
    ("safety", "obstacle_margin_m"),
    ("safety", "approach_clearance_m"),
    ("safety", "approach_tolerance_m"),
    ("safety", "approach_move_max_m"),
    ("safety", "max_unmapped_obstacle_m"),
    ("items", "payload_limit_kg"),
    ("ordering", "sa_final_temp_ratio"),
]

# Every field that must be an int >= 1.
POSITIVE_INT_FIELDS = [
    ("ordering", "exact_max_items"),
    ("ordering", "sa_iterations_per_item"),
    ("ordering", "sa_restarts"),
]


@pytest.fixture
def raw() -> dict:
    """A fresh, editable copy of default.yaml as a plain dict (new copy for every test)."""
    with DEFAULT_YAML.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def key_pattern(section: str, key: str) -> str:
    """Regex that matches the literal text 'section.key' in an error message."""
    return re.escape(f"{section}.{key}")


# --------------------------------------------------------------------------
# Loading the default file
# --------------------------------------------------------------------------

def test_default_config_loads():
    cfg = load_config(DEFAULT_YAML)

    assert cfg.grid.width_m == 50.0
    assert cfg.grid.height_m == 50.0
    assert cfg.grid.cell_m == 0.25
    assert cfg.grid.boundary_is_obstacle is True
    assert cfg.robot.mass_kg == 50.0
    assert cfg.items.payload_limit_kg == 0.5
    assert cfg.ordering.exact_max_items == 17
    assert cfg.ordering.sa_seed == 0
    assert cfg.safety.max_unmapped_obstacle_m == 1.0


def test_load_config_accepts_string_path():
    cfg = load_config(str(DEFAULT_YAML))

    assert cfg.robot.mass_kg == 50.0


def test_config_is_frozen(raw):
    cfg = config_from_dict(raw)

    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.robot.mass_kg = 60.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.robot = None


# --------------------------------------------------------------------------
# Derived values (hand calculations in comments)
# --------------------------------------------------------------------------

def test_derived_values_match_hand_calculation(raw):
    cfg = config_from_dict(raw)

    assert cfg.robot.half_length_m == pytest.approx(0.49)                 # 0.98 / 2
    assert cfg.robot.turn_radius_m == pytest.approx(0.60216, abs=1e-5)    # sqrt(0.49^2 + 0.35^2)
    assert cfg.arm.min_reach_from_center_m == pytest.approx(0.49)         # 0.24 + 0.25
    assert cfg.arm.nominal_reach_from_center_m == pytest.approx(0.64)     # 0.24 + 0.40
    assert cfg.arm.max_reach_from_center_m == pytest.approx(0.74)         # 0.24 + 0.50
    assert cfg.inflation_radius_m == pytest.approx(0.75216, abs=1e-5)     # 0.60216 + 0.15 + 0.0
    assert cfg.sweep_clearance_m == pytest.approx(0.734)                  # 0.584 + 0.15 + 0.0


def test_localization_error_adds_to_both_clearances(raw):
    raw["safety"]["localization_error_m"] = 0.5

    cfg = config_from_dict(raw)

    assert cfg.inflation_radius_m == pytest.approx(1.25216, abs=1e-5)     # 0.60216 + 0.15 + 0.5
    assert cfg.sweep_clearance_m == pytest.approx(1.234)                  # 0.584 + 0.15 + 0.5


def test_turn_radius_matches_formula_for_other_sizes(raw):
    raw["robot"]["length_m"] = 3.0
    raw["robot"]["width_m"] = 4.0

    cfg = config_from_dict(raw)

    assert cfg.robot.turn_radius_m == pytest.approx(2.5)                  # 3-4-5 triangle, halved


# --------------------------------------------------------------------------
# Value checks: numbers, integers, booleans
# --------------------------------------------------------------------------

@pytest.mark.parametrize("section, key", POSITIVE_NUMBER_FIELDS)
@pytest.mark.parametrize("bad_value", BAD_NUMBERS)
def test_positive_number_fields_reject_bad_values(raw, section, key, bad_value):
    raw[section][key] = bad_value

    with pytest.raises(ConfigError, match=key_pattern(section, key)):
        config_from_dict(raw)


@pytest.mark.parametrize("good_value", [0.0, 0, 0.2])
def test_localization_error_may_be_zero_or_positive(raw, good_value):
    raw["safety"]["localization_error_m"] = good_value

    cfg = config_from_dict(raw)

    assert cfg.safety.localization_error_m == good_value


@pytest.mark.parametrize("bad_value", [-0.1, float("nan"), float("inf"), "0", True, None])
def test_localization_error_rejects_bad_values(raw, bad_value):
    raw["safety"]["localization_error_m"] = bad_value

    with pytest.raises(ConfigError, match=key_pattern("safety", "localization_error_m")):
        config_from_dict(raw)


def test_number_fields_accept_ints_and_return_floats(raw):
    raw["robot"]["mass_kg"] = 50

    cfg = config_from_dict(raw)

    assert cfg.robot.mass_kg == 50.0
    assert isinstance(cfg.robot.mass_kg, float)


@pytest.mark.parametrize("section, key", POSITIVE_INT_FIELDS)
@pytest.mark.parametrize("bad_value", [0, -1, 4.5, 4.0, True, "4", None])
def test_integer_fields_reject_bad_values(raw, section, key, bad_value):
    raw[section][key] = bad_value

    with pytest.raises(ConfigError, match=key_pattern(section, key)):
        config_from_dict(raw)


@pytest.mark.parametrize("good_seed", [0, 1, 12345])
def test_sa_seed_accepts_zero_and_positive(raw, good_seed):
    raw["ordering"]["sa_seed"] = good_seed

    cfg = config_from_dict(raw)

    assert cfg.ordering.sa_seed == good_seed


@pytest.mark.parametrize("bad_seed", [-1, 1.0, True, "0", None])
def test_sa_seed_rejects_bad_values(raw, bad_seed):
    raw["ordering"]["sa_seed"] = bad_seed

    with pytest.raises(ConfigError, match=key_pattern("ordering", "sa_seed")):
        config_from_dict(raw)


@pytest.mark.parametrize("good_value", [True, False])
def test_load_aware_flag_accepts_booleans(raw, good_value):
    raw["ordering"]["load_aware"] = good_value

    cfg = config_from_dict(raw)

    assert cfg.ordering.load_aware is good_value


@pytest.mark.parametrize("bad_value", [1, 0, "true", "yes", None])
def test_load_aware_flag_rejects_non_booleans(raw, bad_value):
    raw["ordering"]["load_aware"] = bad_value

    with pytest.raises(ConfigError, match=key_pattern("ordering", "load_aware")):
        config_from_dict(raw)


@pytest.mark.parametrize("good_value", [True, False])
def test_boundary_flag_accepts_booleans(raw, good_value):
    raw["grid"]["boundary_is_obstacle"] = good_value

    cfg = config_from_dict(raw)

    assert cfg.grid.boundary_is_obstacle is good_value


@pytest.mark.parametrize("bad_value", [1, 0, "true", "yes", None])
def test_boundary_flag_rejects_non_booleans(raw, bad_value):
    raw["grid"]["boundary_is_obstacle"] = bad_value

    with pytest.raises(ConfigError, match=key_pattern("grid", "boundary_is_obstacle")):
        config_from_dict(raw)


# --------------------------------------------------------------------------
# Structure: sections and keys
# --------------------------------------------------------------------------

def test_missing_key_is_named_in_error(raw):
    del raw["robot"]["mass_kg"]

    with pytest.raises(ConfigError, match=r"missing key\(s\): robot\.mass_kg"):
        config_from_dict(raw)


def test_typo_key_is_rejected_as_unknown(raw):
    raw["robot"]["mass_kgs"] = 50.0

    with pytest.raises(ConfigError, match=r"unknown key\(s\): robot\.mass_kgs"):
        config_from_dict(raw)


def test_renamed_key_reports_missing_first(raw):
    raw["robot"]["mass_kgs"] = raw["robot"].pop("mass_kg")

    with pytest.raises(ConfigError, match=r"missing key\(s\): robot\.mass_kg"):
        config_from_dict(raw)


def test_missing_section_is_named(raw):
    del raw["items"]

    with pytest.raises(ConfigError, match=r"missing section\(s\): items"):
        config_from_dict(raw)


def test_unknown_section_is_named(raw):
    raw["robots"] = {}

    with pytest.raises(ConfigError, match=r"unknown section\(s\): robots"):
        config_from_dict(raw)


@pytest.mark.parametrize("bad_section", [None, [1, 2], "robot", 5])
def test_section_must_be_a_mapping(raw, bad_section):
    raw["robot"] = bad_section

    with pytest.raises(ConfigError, match=r"section 'robot' must be a mapping"):
        config_from_dict(raw)


@pytest.mark.parametrize("bad_top_level", [None, [1, 2], "grid", 42])
def test_top_level_must_be_a_mapping(bad_top_level):
    with pytest.raises(ConfigError, match="config must be a mapping of sections"):
        config_from_dict(bad_top_level)


# --------------------------------------------------------------------------
# Cross-field rules (each test breaks exactly one rule)
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key, value",
    [
        ("reach_min_m", 0.45),     # 0.45 > nominal 0.40
        ("reach_min_m", 0.40),     # equal to nominal: must be strictly less
        ("reach_nominal_m", 0.55), # 0.55 > max 0.50
        ("reach_max_m", 0.60),     # 0.60 > sweep radius 0.584
    ],
)
def test_arm_reach_order_is_enforced(raw, key, value):
    raw["arm"][key] = value

    with pytest.raises(ConfigError, match=re.escape("reach_min_m < reach_nominal_m")):
        config_from_dict(raw)


def test_reach_max_may_equal_sweep_radius(raw):
    raw["arm"]["reach_max_m"] = 0.584   # == sweep_radius_m; stop band end 0.72 <= 0.824

    cfg = config_from_dict(raw)

    assert cfg.arm.reach_max_m == 0.584


def test_stop_band_start_must_be_within_reach(raw):
    raw["arm"]["reach_nominal_m"] = 0.30   # band start 0.54 - 0.08 = 0.46 < min reach 0.49

    with pytest.raises(ConfigError, match="starts the stop band"):
        config_from_dict(raw)


def test_stop_band_end_must_be_within_reach(raw):
    raw["arm"]["reach_nominal_m"] = 0.45   # band end 0.69 + 0.08 = 0.77 > max reach 0.74

    with pytest.raises(ConfigError, match="ends the stop band"):
        config_from_dict(raw)


@pytest.mark.parametrize("cell", [0.70, 0.80])   # robot width is 0.70; must be strictly smaller
def test_cell_must_be_smaller_than_robot_width(raw, cell):
    raw["grid"]["cell_m"] = cell

    with pytest.raises(ConfigError, match=re.escape("must be smaller than robot.width_m")):
        config_from_dict(raw)


def test_cell_must_not_exceed_map_size(raw):
    raw["grid"]["width_m"] = 0.2   # cell 0.25 > map width 0.2 (and 0.25 < robot width 0.70)

    with pytest.raises(ConfigError, match="must not exceed the map size"):
        config_from_dict(raw)


def test_exact_max_items_accepts_limit(raw):
    raw["ordering"]["exact_max_items"] = 20

    cfg = config_from_dict(raw)

    assert cfg.ordering.exact_max_items == 20


def test_exact_max_items_rejects_above_limit(raw):
    raw["ordering"]["exact_max_items"] = 21

    with pytest.raises(ConfigError, match=re.escape("ordering.exact_max_items (21) must be <= 20")):
        config_from_dict(raw)


@pytest.mark.parametrize("ratio", [1.0, 1.5])
def test_sa_final_temp_ratio_must_be_below_one(raw, ratio):
    raw["ordering"]["sa_final_temp_ratio"] = ratio

    with pytest.raises(ConfigError, match="never cools down"):
        config_from_dict(raw)


def test_sa_final_temp_ratio_just_below_one_is_accepted(raw):
    raw["ordering"]["sa_final_temp_ratio"] = 0.999

    cfg = config_from_dict(raw)

    assert cfg.ordering.sa_final_temp_ratio == 0.999


# --------------------------------------------------------------------------
# load_config: file problems
# --------------------------------------------------------------------------

def test_load_config_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="cannot read config file"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_directory_instead_of_file(tmp_path):
    with pytest.raises(ConfigError, match="cannot read config file"):
        load_config(tmp_path)


def test_load_config_invalid_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("grid: [1, 2\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(bad)


def test_load_config_empty_file(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")

    with pytest.raises(ConfigError, match="config must be a mapping of sections"):
        load_config(empty)


def test_load_config_round_trip_of_edited_copy(tmp_path, raw):
    raw["robot"]["mass_kg"] = 55.5
    edited = tmp_path / "edited.yaml"
    edited.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(edited)

    assert cfg.robot.mass_kg == 55.5
    assert math.isclose(cfg.robot.turn_radius_m, 0.60216, abs_tol=1e-5)
