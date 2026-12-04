from dataclasses import dataclass
from pathlib import Path
import math
import yaml

_ITEM_KEYS = {"id", "x_m", "y_m", "weight_kg", "radius_m"}
_CIRCLE_KEYS = {"id", "type", "x_m", "y_m", "radius_m"}
_POLYGON_KEYS = {"id", "type", "points_m"}
_HOME_KEYS = {"x_m", "y_m"}
_TOP_KEYS = {"frame", "home", "obstacles", "items"}
_MIN_POLYGON_AREA_M2 = 1e-9

class MapError(ValueError) :
    """ Raised when the map is missing, malformed, or invalid. """

@dataclass (frozen= True)
class Home:
    x_m: float
    y_m: float

@dataclass(frozen=True)
class CircleObstacle:  
    id: str
    x_m: float
    y_m: float
    radius_m: float
@dataclass(frozen=True)
class PolygonObstacle: 
    id: str
    points_m:tuple[tuple[float, float], ...]
@dataclass(frozen=True)
class Item:
    id: str
    x_m: float
    y_m: float
    weight_kg: float
    radius_m: float
@dataclass(frozen=True)
class World:
    home: Home
    obstacles: tuple[CircleObstacle | PolygonObstacle, ...]
    items: tuple[Item, ...]


def _finite(value, where: str) -> float :
    if isinstance(value, bool) or not isinstance(value, (int, float)) :
        raise MapError(f"{where} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) :
        raise MapError(f"{where} must be finite, got {value}")
    return value

def _positive(value, where: str) -> float :
    value = _finite(value, where)
    if value <= 0 :
        raise MapError(f"{where} must be > 0, got {value}")
    return value

def _text_id(value, where: str) -> str :
    if not isinstance(value, str) or not value.strip() :
        raise MapError(f"{where} must be a non-empty string, got {value!r}")
    return value

def _exact_keys(entry: dict, expected: set, where: str) -> None :
    actual = set(entry)
    missing = sorted(expected - actual)
    if missing :
        raise MapError(f"{where} is missing key(s): " + ", ".join(missing))
    unknown = sorted(actual - expected)
    if unknown :
        raise MapError(f"{where} has unknown key(s): " + ", ".join(unknown))

def _parse_home(entry, where: str) -> Home :
    if not isinstance(entry, dict) :
        raise MapError(f"{where} must be a mapping, got {entry!r}")
    _exact_keys(entry, _HOME_KEYS, where)
    return Home(
        x_m = _finite(entry["x_m"], f"{where}.x_m"),
        y_m = _finite(entry["y_m"], f"{where}.y_m")
    )

def _parse_circle(entry, where: str) -> CircleObstacle :
    _exact_keys(entry, _CIRCLE_KEYS, where)
    return CircleObstacle(
        id = _text_id(entry["id"], f"{where}.id"),
        x_m = _finite(entry["x_m"], f"{where}.x_m"),
        y_m = _finite(entry["y_m"], f"{where}.y_m"),
        radius_m = _positive(entry["radius_m"], f"{where}.radius_m")
    )

def _polygon_area(points) -> float:
    total = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0

def _parse_polygon(entry: dict, where: str) -> PolygonObstacle :
    _exact_keys(entry, _POLYGON_KEYS, where)
    obstacle_id = _text_id(entry["id"], f"{where}.id")
    raw = entry["points_m"]
    if not isinstance(raw, (list, tuple)) or len(raw) < 3 :
        raise MapError(f"{where}.points_m must be a list of at least 3 points, got {raw!r}")
    collected = []
    for j, p in enumerate(raw) :
        if not isinstance(p, (list, tuple)) or len(p) != 2 :
            raise MapError(f"{where}.points_m[{j}] must be a pair [x, y], got {p!r}")
        x = _finite(p[0], f"{where}.points_m[{j}][0]")
        y = _finite(p[1], f"{where}.points_m[{j}][1]")
        collected.append((x,y))
    points = tuple(collected)
    if _polygon_area(points) < _MIN_POLYGON_AREA_M2 :
        raise MapError(f"{where}.points_m encloses zero area")
    return PolygonObstacle(
        id = obstacle_id,
        points_m = points
    )

def _parse_obstacle(entry, where: str) -> CircleObstacle | PolygonObstacle :
    if not isinstance(entry, dict) :
        raise MapError(f"{where} must be a mapping, got {entry!r}")
    kind = entry.get("type")
    if kind == "circle" :
        return _parse_circle(entry, where)
    if kind == "polygon" :
        return _parse_polygon(entry, where)
    raise MapError(f"{where}.type must be 'circle' or 'polygon', got {kind!r}")



def _parse_item(entry, where: str) -> Item:
    """Validate one items[] entry. `where` is its path, e.g. 'items[3]'."""
    if not isinstance(entry, dict):
        raise MapError(f"{where} must be a mapping, got {entry!r}")   # layer 3
    _exact_keys(entry, _ITEM_KEYS, where)                               # layer 3
    return Item(                                                         # layer 4
        id=_text_id(entry["id"], f"{where}.id"),
        x_m=_finite(entry["x_m"], f"{where}.x_m"),
        y_m=_finite(entry["y_m"], f"{where}.y_m"),
        weight_kg=_positive(entry["weight_kg"], f"{where}.weight_kg"),
        radius_m=_positive(entry["radius_m"], f"{where}.radius_m"),
    )
    

def world_from_dict(data: dict) -> World:
    """Validate a parsed map dict and return a frozen World. Raises MapError.

    Checks the map's form only (types, keys, numbers, unique ids, polygon area).
    Whether items are collectable (weight, inside the map, reachable) is decided
    later by the planner, which skips such items with a reason instead of failing.
    """
    if not isinstance(data, dict):
        raise MapError(f"map must be a mapping, got {type(data).__name__}")
    _exact_keys(data, _TOP_KEYS, "map")

    if data["frame"] != "local_en":
        raise MapError(f"frame must be 'local_en', got {data['frame']!r}")

    home = _parse_home(data["home"], "home")

    obstacles = []
    seen_obstacle_ids = set()
    for i, entry in enumerate(_require_list(data["obstacles"], "obstacles")):
        obstacle = _parse_obstacle(entry, f"obstacles[{i}]")
        if obstacle.id in seen_obstacle_ids:
            raise MapError(f"duplicate obstacle id {obstacle.id!r} at obstacles[{i}]")
        seen_obstacle_ids.add(obstacle.id)
        obstacles.append(obstacle)

    items = []
    seen_item_ids = set()
    for i, entry in enumerate(_require_list(data["items"], "items")):
        item = _parse_item(entry, f"items[{i}]")
        if item.id in seen_item_ids:
            raise MapError(f"duplicate item id {item.id!r} at items[{i}]")
        seen_item_ids.add(item.id)
        items.append(item)

    return World(home=home, obstacles=tuple(obstacles), items=tuple(items))


def _require_list(value, where: str) -> list:
    """Return value if it is a list. A blank YAML key (None) is rejected on purpose."""
    if not isinstance(value, list):
        raise MapError(f"{where} must be a list (use [] for none), got {value!r}")
    return value


def load_world(path: str | Path) -> World:
    """Read a YAML map file and return a validated World. Raises MapError."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except OSError as err:
        raise MapError(f"cannot read map file {path}: {err}") from err
    except yaml.YAMLError as err:
        raise MapError(f"invalid YAML in {path}: {err}") from err
    return world_from_dict(data)