from dataclasses import dataclass, fields
import math
import yaml
from pathlib import Path

class ConfigError(ValueError) :
    """ Raised when the configuration file is missing, malformed, or inconsistent. """

@dataclass(frozen=True)
class GridConfig :
    width_m: float
    height_m: float
    cell_m: float
    boundary_is_obstacle: bool

@dataclass(frozen=True)
class RobotConfig :
    length_m: float
    width_m: float
    mass_kg: float

    @property
    def half_length_m(self) -> float :
        """ Half length of the robot """
        return (self.length_m / 2)

    @property
    def turn_radius_m(self) -> float :
        """ The turn radius of the robot """
        return (math.hypot(self.length_m / 2, self.width_m / 2))

@dataclass(frozen=True)
class ArmConfig :
    axis_ahead_of_center_m: float
    reach_min_m: float
    reach_nominal_m: float
    reach_max_m: float
    sweep_radius_m: float

    @property
    def min_reach_from_center_m(self) -> float :
        return (self.axis_ahead_of_center_m + self.reach_min_m)

    @property
    def nominal_reach_from_center_m(self) -> float :
        return (self.axis_ahead_of_center_m + self.reach_nominal_m)

    @property
    def max_reach_from_center_m(self) -> float :
        return (self.axis_ahead_of_center_m + self.reach_max_m)

@dataclass(frozen=True)
class SafetyConfig :
    obstacle_margin_m: float
    localization_error_m: float
    approach_clearance_m: float
    approach_tolerance_m: float
    approach_move_max_m: float
    max_unmapped_obstacle_m: float

@dataclass(frozen=True)
class ItemsConfig :
    payload_limit_kg: float

@dataclass(frozen=True)
class OrderingConfig :
    exact_max_items: int
    sa_iterations_per_item: int
    sa_restarts: int
    sa_seed: int
    sa_final_temp_ratio: float
    load_aware: bool

@dataclass(frozen=True)
class Config :
    """ All planner settings, validated. Build with load_config() or config_from_dict(). """
    grid: GridConfig
    robot: RobotConfig
    arm: ArmConfig
    safety: SafetyConfig
    items: ItemsConfig
    ordering: OrderingConfig

    @property
    def inflation_radius_m(self) -> float :
        return (self.robot.turn_radius_m + self.safety.obstacle_margin_m + self.safety.localization_error_m)

    @property
    def sweep_clearance_m(self) -> float :
        return (self.arm.sweep_radius_m + self.safety.obstacle_margin_m + self.safety.localization_error_m)


def _number(section: dict, key: str, where: str, *, allow_zero: bool = False) -> float :
    """
    Read section[key] as a finite float > 0 (or >= 0 if allow_zero).
    'where' is e.g. 'robot'
    """
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) :
        raise ConfigError(f"{where}.{key} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) :
        raise ConfigError(f"{where}.{key} must be finite, got {value}")
    if value < 0 or (value == 0 and not allow_zero) :
        raise ConfigError(f"{where}.{key} must be {'>= 0' if allow_zero else '> 0'}. got {value}")
    return value

def _integer(section: dict, key: str, where: str, *, minimum: int = 1) -> int :
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int) :
        raise ConfigError(f"{where}.{key} must be an integer, got {value!r}.")
    if value < minimum :
        raise ConfigError(f"{where}.{key} must be >= {minimum}, got {value}")
    return value

def _boolean(section: dict, key: str, where: str) -> bool :
    value = section[key]
    if not isinstance(value, bool) :
        raise ConfigError(f"{where}.{key} must be a boolean, got {value!r}")
    return value

def _section(data: dict, name: str, cls: type) -> dict :
    if name not in data :
        raise ConfigError(f"missing section '{name}'.")
    s = data[name]
    if not isinstance(s, dict) :
        raise ConfigError(f"section '{name}' must be a mapping, got {s!r}")
    expected = {f.name for f in fields(cls)}
    actual = set(s)
    missing = sorted(expected - actual)
    if missing :
        raise ConfigError("missing key(s): " + ", ".join(f"{name}.{k}" for k in missing))
    unknown = sorted(actual - expected)
    if unknown :
        raise ConfigError("unknown key(s): " + ", ".join(f"{name}.{k}" for k in unknown))
    return s

def _build_grid(data: dict) -> GridConfig :
    s = _section(data, "grid", GridConfig)
    return GridConfig(
        width_m = _number(s, "width_m", "grid"),
        height_m = _number(s, "height_m", "grid"),
        cell_m = _number(s, "cell_m", "grid"),
        boundary_is_obstacle = _boolean(s, "boundary_is_obstacle", "grid")
    )

def _build_robot(data: dict) -> RobotConfig :
    s = _section(data, "robot", RobotConfig)
    return RobotConfig(
        length_m = _number(s, "length_m", "robot"),
        width_m = _number(s, "width_m", "robot"),
        mass_kg = _number(s, "mass_kg", "robot")
    )

def _build_arm(data: dict) -> ArmConfig :
    s = _section(data, "arm", ArmConfig)
    return ArmConfig(
        axis_ahead_of_center_m = _number(s, "axis_ahead_of_center_m", "arm"),
        reach_min_m = _number(s, "reach_min_m", "arm"),
        reach_nominal_m = _number(s, "reach_nominal_m", "arm"),
        reach_max_m = _number(s, "reach_max_m", "arm"),
        sweep_radius_m = _number(s, "sweep_radius_m", "arm")
    )

def _build_safety(data: dict) -> SafetyConfig :
    s = _section(data, "safety", SafetyConfig)
    return SafetyConfig(
        obstacle_margin_m = _number(s, "obstacle_margin_m", "safety"),
        localization_error_m = _number(s, "localization_error_m", "safety", allow_zero=True),
        approach_clearance_m = _number(s, "approach_clearance_m", "safety"),
        approach_tolerance_m = _number(s, "approach_tolerance_m", "safety"),
        approach_move_max_m = _number(s, "approach_move_max_m", "safety"),
        max_unmapped_obstacle_m = _number(s, "max_unmapped_obstacle_m", "safety")
    )

def _build_items(data: dict) -> ItemsConfig :
    s = _section(data, "items", ItemsConfig)
    return ItemsConfig(
        payload_limit_kg = _number(s, "payload_limit_kg", "items")
    )

def _build_ordering(data: dict) -> OrderingConfig :
    s = _section(data, "ordering", OrderingConfig)
    return OrderingConfig(
        exact_max_items = _integer(s, "exact_max_items", "ordering"),
        sa_iterations_per_item = _integer(s, "sa_iterations_per_item", "ordering"),
        sa_restarts = _integer(s, "sa_restarts", "ordering"),
        sa_seed = _integer(s, "sa_seed", "ordering", minimum=0),
        sa_final_temp_ratio = _number(s, "sa_final_temp_ratio", "ordering"),
        load_aware = _boolean(s, "load_aware", "ordering")
    )

_SECTIONS = ("grid", "robot", "arm", "safety", "items", "ordering")
_MAX_EXACT_ITEMS = 20  # Held-Karp at n=20: ~170 MB and ~3 s on the TX2


def config_from_dict(data: dict) -> Config:
    """Validate a parsed config dict and return a frozen Config. Raises ConfigError."""
    if not isinstance(data, dict):
        raise ConfigError(
            f"config must be a mapping of sections, got {type(data).__name__}"
        )
    missing = sorted(set(_SECTIONS) - set(data))
    if missing:
        raise ConfigError("missing section(s): " + ", ".join(missing))
    unknown = sorted(set(data) - set(_SECTIONS))
    if unknown:
        raise ConfigError("unknown section(s): " + ", ".join(unknown))
    cfg = Config(
        grid=_build_grid(data),
        robot=_build_robot(data),
        arm=_build_arm(data),
        safety=_build_safety(data),
        items=_build_items(data),
        ordering=_build_ordering(data),
    )
    _check_consistency(cfg)
    return cfg

def _check_consistency(cfg: Config) -> None:
    """Check rules that involve more than one value. Raises ConfigError on the first broken rule."""
    arm, safety, grid = cfg.arm, cfg.safety, cfg.grid

    if not (arm.reach_min_m < arm.reach_nominal_m < arm.reach_max_m <= arm.sweep_radius_m):
        raise ConfigError(
            "arm values must satisfy reach_min_m < reach_nominal_m < reach_max_m <= sweep_radius_m, "
            f"got {arm.reach_min_m} / {arm.reach_nominal_m} / {arm.reach_max_m} / {arm.sweep_radius_m}"
        )

    band_start = arm.nominal_reach_from_center_m - safety.approach_tolerance_m
    if band_start < arm.min_reach_from_center_m:
        raise ConfigError(
            f"safety.approach_tolerance_m ({safety.approach_tolerance_m}) starts the stop band at "
            f"{band_start:.3f} m from the robot centre, closer than the arm's minimum reach "
            f"{arm.min_reach_from_center_m:.3f} m"
        )

    band_end = arm.nominal_reach_from_center_m + safety.approach_tolerance_m
    if band_end > arm.max_reach_from_center_m:
        raise ConfigError(
            f"safety.approach_tolerance_m ({safety.approach_tolerance_m}) ends the stop band at "
            f"{band_end:.3f} m from the robot centre, beyond the arm's maximum reach "
            f"{arm.max_reach_from_center_m:.3f} m"
        )

    if not grid.cell_m < cfg.robot.width_m:
        raise ConfigError(
            f"grid.cell_m ({grid.cell_m}) must be smaller than robot.width_m ({cfg.robot.width_m})"
        )

    if grid.cell_m > min(grid.width_m, grid.height_m):
        raise ConfigError(
            f"grid.cell_m ({grid.cell_m}) must not exceed the map size "
            f"({grid.width_m} x {grid.height_m} m)"
        )

    if cfg.ordering.exact_max_items > _MAX_EXACT_ITEMS:
        raise ConfigError(
            f"ordering.exact_max_items ({cfg.ordering.exact_max_items}) must be <= {_MAX_EXACT_ITEMS}: "
            "Held-Karp memory and time grow ~2x per item and exceed the TX2 budget beyond that"
        )

    if not cfg.ordering.sa_final_temp_ratio < 1:
        raise ConfigError(
            f"ordering.sa_final_temp_ratio ({cfg.ordering.sa_final_temp_ratio}) must be < 1, "
            "otherwise simulated annealing never cools down"
        )

def load_config(path: str | Path) -> Config :
    """ Read a YAML config file and return a validated Config. Raises ConfigError """
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except OSError as err:
        raise ConfigError(f"cannot read config file {path}: {err}") from err
    except yaml.YAMLError as err:
        raise ConfigError(f"invalid YAML in {path}: {err}") from err
    return config_from_dict(data)

