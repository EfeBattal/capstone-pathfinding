from dataclasses import dataclass, fields
import math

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
        return (math.sqrt(((self.length_m / 2)**2) + ((self.width_m / 2)**2)))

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
        return (self.axis_ahead_of_center + self.reach_nominal_m)

    @property
    def max_reach_from_center_m(self) -> float :
        return (self.axis_ahead_of_center_m + self.reach_max_m)

@dataclass(frozen=True)
class SafetyConfig :
    obstacle_margin_m: float
    localization_error_m: float
    approach_clearance_m: float
    approach_tolerance_m: float

@dataclass(frozen=True)
class ItemsConfig :
    payload_limit_kg: float

@dataclass(frozen=True)
class OrderingConfig :
    extact_max_items: int
    sa_iterations_per_item: int
    sa_restarts: int
    sa_seed: int
    sa_final_temp_ratio: float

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
    Read section[key] as a finite float > 0 (or >= 0 i allow_zero).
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
        raise ConfigError(f"missing section {name}.")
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

