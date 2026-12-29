""" Occupancy grid: the map turned into cells where the robot centre may or may not be. """
import math
import numpy as np

from walle_planner.config import Config, ConfigError
from walle_planner.world import CircleObstacle, PolygonObstacle, World

Obstacle = CircleObstacle | PolygonObstacle

_CELL_COUNT_TOLERANCE = 1e-6   # relative; 50.0 / 0.25 must count as exactly 200 cells


class Grid :
    """
    The planning area as ny x nx square cells. Build with build_grid().

    Conventions every other module relies on:
      - A cell is (ix, iy). ix counts east from the west edge, iy counts north from the south edge.
      - Arrays are indexed [iy, ix] (row = north index, column = east index).
      - A cell's flat id is iy * nx + ix. The search graph uses flat ids.
      - A cell stands for "the robot centre is at this cell's centre point".

    clearance_m[iy, ix]: distance (m) from the cell centre to the nearest obstacle surface or map edge.
                         Negative inside an obstacle, inf when there is nothing to hit.
    free[iy, ix]:        True when the robot centre may be there: clearance_m >= inflation_radius_m
                         and outside every item disk.
    item_disks:          uncollected litter, {item_id: (x_m, y_m, radius_m)}. The robot centre stays radius_m
                         from each one so the body never runs it over. Not grown by the inflation radius.
    version:             goes up by 1 every time free changes. Search graphs use it to notice they are stale.
    """

    def __init__(self, width_m: float, height_m: float, cell_m: float, boundary_is_obstacle: bool,
                 inflation_radius_m: float, obstacles: tuple[Obstacle, ...] = ()) :
        if not (math.isfinite(cell_m) and cell_m > 0) :
            raise ValueError(f"cell_m must be a finite number > 0, got {cell_m}")
        if not (math.isfinite(inflation_radius_m) and inflation_radius_m >= 0) :
            raise ValueError(f"inflation_radius_m must be a finite number >= 0, got {inflation_radius_m}")

        self.nx = _cell_count(width_m, cell_m, "grid.width_m")
        self.ny = _cell_count(height_m, cell_m, "grid.height_m")
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.cell_m = float(cell_m)
        self.boundary_is_obstacle = boundary_is_obstacle
        self.inflation_radius_m = float(inflation_radius_m)
        self.obstacles = tuple(obstacles)
        self.version = 0
        self.item_disks = {}

        xs = (np.arange(self.nx) + 0.5) * self.cell_m
        ys = (np.arange(self.ny) + 0.5) * self.cell_m
        self._x_centres, self._y_centres = np.meshgrid(xs, ys)   # both shaped (ny, nx)

        self.clearance_m = self.clearance_at(self._x_centres, self._y_centres)
        self.free = self.clearance_m >= self.inflation_radius_m
        self._half_diagonal = self.cell_m * math.sqrt(2.0) / 2.0
        self._item_count = np.zeros(self.shape, dtype=np.int32)   # how many item disks cover each cell centre
        self._item_near = np.zeros(self.shape, dtype=np.int32)    # ... with their radius grown by half a cell diagonal

    @property
    def shape(self) -> tuple[int, int] :
        """ (ny, nx), the shape of clearance_m and free """
        return (self.ny, self.nx)

    @property
    def cell_count(self) -> int :
        return (self.nx * self.ny)

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int] :
        """ The cell (ix, iy) that contains point (x, y). It can be outside the grid: check in_bounds(). """
        return (math.floor(x_m / self.cell_m), math.floor(y_m / self.cell_m))

    def cell_to_world(self, ix: int, iy: int) -> tuple[float, float] :
        """ Centre point (x, y) of cell (ix, iy), in metres. """
        return ((ix + 0.5) * self.cell_m, (iy + 0.5) * self.cell_m)

    def in_bounds(self, ix: int, iy: int) -> bool :
        return (0 <= ix < self.nx and 0 <= iy < self.ny)

    def is_free(self, ix: int, iy: int) -> bool :
        """ True if (ix, iy) is inside the grid and the robot centre may be there. """
        return (self.in_bounds(ix, iy) and bool(self.free[iy, ix]))

    def cell_id(self, ix: int, iy: int) -> int :
        """ Flat id of cell (ix, iy). Raises ValueError outside the grid. """
        if not self.in_bounds(ix, iy) :
            raise ValueError(f"cell ({ix}, {iy}) is outside the {self.nx} x {self.ny} grid")
        return (iy * self.nx + ix)

    def cell_from_id(self, cell: int) -> tuple[int, int] :
        """ (ix, iy) of a flat cell id. Raises ValueError for an id outside the grid. """
        if not 0 <= cell < self.cell_count :
            raise ValueError(f"cell id {cell} is outside the grid (0 to {self.cell_count - 1})")
        iy, ix = divmod(int(cell), self.nx)
        return (ix, iy)

    def clearance_at(self, x_m, y_m) :
        """
        Exact distance (m) from point(s) (x, y) to the nearest obstacle surface or map edge.
        Negative inside an obstacle, inf when there is nothing to hit.
        Takes numbers or numpy arrays. approach.py uses it to check the arm sweep at points that are not cell centres.
        """
        xs = np.asarray(x_m, dtype=float)
        ys = np.asarray(y_m, dtype=float)
        clearance = np.full(np.broadcast(xs, ys).shape, np.inf)
        if self.boundary_is_obstacle :
            clearance = np.minimum(clearance, _boundary_distance(xs, ys, self.width_m, self.height_m))
        for obstacle in self.obstacles :
            clearance = np.minimum(clearance, obstacle_distance(obstacle, xs, ys))
        if clearance.ndim == 0 :
            return float(clearance)
        return clearance

    def add_blocked_disk(self, x_m: float, y_m: float, radius_m: float, obstacle_id: str) -> int :
        """
        Add an obstacle found at runtime (not on the map) as a disk, and grow it like any other obstacle.
        The executive picks the radius: the largest unmapped obstacle plus the sensor's position uncertainty.
        Returns how many cells went from free to blocked. Raises ValueError for bad values or a repeated id.
        """
        _check_disk(x_m, y_m, radius_m, "blocked disk")
        if any(obstacle.id == obstacle_id for obstacle in self.obstacles) :
            raise ValueError(f"obstacle id {obstacle_id!r} is already in the grid")

        disk = CircleObstacle(id = obstacle_id, x_m = float(x_m), y_m = float(y_m), radius_m = float(radius_m))
        distance = obstacle_distance(disk, self._x_centres, self._y_centres)
        newly_blocked = self.free & (distance < self.inflation_radius_m)

        self.obstacles = self.obstacles + (disk,)
        self.clearance_m = np.minimum(self.clearance_m, distance)
        self.free = self.free & ~newly_blocked
        self.version += 1
        return int(newly_blocked.sum())

    def add_item_disk(self, item_id: str, x_m: float, y_m: float, radius_m: float) -> int :
        """
        Mark an uncollected item: the robot centre must stay at least radius_m from it.
        build_grid() passes turn radius + item radius + approach_clearance_m, which already accounts for
        the robot's size, so item disks are NOT grown by the inflation radius (that would block the item's
        own approach cells). Returns how many cells went from free to blocked.
        Raises ValueError for bad values or an item that already has a disk.
        """
        _check_disk(x_m, y_m, radius_m, "item disk")
        if item_id in self.item_disks :
            raise ValueError(f"item {item_id!r} already has a disk in the grid")
        x_m, y_m, radius_m = float(x_m), float(y_m), float(radius_m)
        rows, cols, disk = self._disk_window(x_m, y_m, radius_m)
        newly_blocked = int((self.free[rows, cols] & disk).sum())

        self.item_disks[item_id] = (x_m, y_m, radius_m)
        self._item_count[rows, cols] += disk
        self._refresh_free(rows, cols)
        rows, cols, near = self._disk_window(x_m, y_m, radius_m + self._half_diagonal)
        self._item_near[rows, cols] += near
        self.version += 1
        return newly_blocked

    def remove_item_disk(self, item_id: str) -> int :
        """ The item was collected: drop its disk. Returns how many cells became free again. Raises KeyError if unknown. """
        if item_id not in self.item_disks :
            raise KeyError(f"no item disk {item_id!r} in the grid")
        x_m, y_m, radius_m = self.item_disks.pop(item_id)

        # Subtract this disk only. A cell another item still covers keeps a count above 0 and stays blocked.
        rows, cols, disk = self._disk_window(x_m, y_m, radius_m)
        before = self.free[rows, cols].copy()
        self._item_count[rows, cols] -= disk
        self._refresh_free(rows, cols)
        freed = int((self.free[rows, cols] & ~before).sum())
        rows, cols, near = self._disk_window(x_m, y_m, radius_m + self._half_diagonal)
        self._item_near[rows, cols] -= near
        self.version += 1
        return freed

    def in_item_disk(self, x_m, y_m, ignore: str | None = None) :
        """
        True where point(s) (x, y) are inside any item disk other than `ignore`.
        approach.py uses it so the final move toward one item doesn't run over another.
        """
        xs = np.asarray(x_m, dtype=float)
        ys = np.asarray(y_m, dtype=float)
        inside = np.zeros(np.broadcast(xs, ys).shape, dtype=bool)
        for item_id, (x, y, radius) in self.item_disks.items() :
            if item_id != ignore :
                inside = inside | (np.hypot(xs - x, ys - y) < radius)
        if inside.ndim == 0 :
            return bool(inside)
        return inside

    def surely_free_at(self, x_m, y_m) -> np.ndarray :
        """
        True where a point is GUARANTEED to be a valid robot centre without any geometry: its cell's centre is at least
        half a cell diagonal further from every obstacle and item disk than needed. Any point in the cell is at most that
        far from the centre, and distance changes by at most the distance moved, so the point is safe too.
        False means "check exactly", not "blocked". Outside the grid is always False. Used to make waypoints.py fast.
        """
        xs = np.asarray(x_m, dtype=float)
        ys = np.asarray(y_m, dtype=float)
        ix = np.floor(xs / self.cell_m).astype(np.int64)
        iy = np.floor(ys / self.cell_m).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        result = np.zeros(np.broadcast(xs, ys).shape, dtype=bool)
        mask = self._surely_free_mask()
        result[inside] = mask[iy[inside], ix[inside]]
        return result

    def _surely_free_mask(self) -> np.ndarray :
        """ Cells whose centre clears everything by an extra half cell diagonal. Cached until the grid changes. """
        if getattr(self, "_surely_free_version", None) != self.version :
            self._surely_free = (self.clearance_m >= self.inflation_radius_m + self._half_diagonal) & (self._item_near == 0)
            self._surely_free_version = self.version
        return self._surely_free

    def _refresh_free(self, rows: slice, cols: slice) -> None :
        """ Recompute free in one window from the obstacle clearance and the item counts. """
        self.free[rows, cols] = (self.clearance_m[rows, cols] >= self.inflation_radius_m) & (self._item_count[rows, cols] == 0)

    def _disk_window(self, x_m: float, y_m: float, radius_m: float) -> tuple[slice, slice, np.ndarray] :
        """
        (rows, cols, mask): the square of cells that can hold a centre closer than radius_m to (x, y), clipped to the grid,
        and which of them do. Every cell outside the square is at least radius_m away, so nothing is missed.
        """
        ix_lo = max(math.floor((x_m - radius_m) / self.cell_m), 0)
        ix_hi = min(math.floor((x_m + radius_m) / self.cell_m), self.nx - 1)
        iy_lo = max(math.floor((y_m - radius_m) / self.cell_m), 0)
        iy_hi = min(math.floor((y_m + radius_m) / self.cell_m), self.ny - 1)
        if ix_lo > ix_hi or iy_lo > iy_hi :
            return (slice(0, 0), slice(0, 0), np.zeros((0, 0), dtype=bool))
        rows, cols = slice(iy_lo, iy_hi + 1), slice(ix_lo, ix_hi + 1)
        mask = np.hypot(self._x_centres[rows, cols] - x_m, self._y_centres[rows, cols] - y_m) < radius_m
        return (rows, cols, mask)


def build_grid(cfg: Config, world: World) -> Grid :
    """
    The grid for this config and map: known obstacles drawn and grown by the inflation radius,
    plus a disk around every item so paths don't run over litter (remove_item_disk() once it is collected).
    Every item gets a disk, even ones the planner will skip: a too-heavy item is still on the floor.
    """
    grid = Grid(
        width_m = cfg.grid.width_m,
        height_m = cfg.grid.height_m,
        cell_m = cfg.grid.cell_m,
        boundary_is_obstacle = cfg.grid.boundary_is_obstacle,
        inflation_radius_m = cfg.inflation_radius_m,
        obstacles = world.obstacles
    )
    for item in world.items :
        grid.add_item_disk(item.id, item.x_m, item.y_m, item_disk_radius(cfg, item))
    return grid


def item_disk_radius(cfg: Config, item) -> float :
    """ How close the robot centre may come to an item: turning on the spot there must not touch it. """
    return (cfg.robot.turn_radius_m + item.radius_m + cfg.safety.approach_clearance_m)


def obstacle_distance(obstacle: Obstacle, xs, ys) -> np.ndarray :
    """ Signed distance from each point to the obstacle's surface: negative inside, 0 on it, positive outside. """
    if isinstance(obstacle, CircleObstacle) :
        return (np.hypot(xs - obstacle.x_m, ys - obstacle.y_m) - obstacle.radius_m)
    if isinstance(obstacle, PolygonObstacle) :
        return _polygon_distance(obstacle.points_m, xs, ys)
    raise TypeError(f"unknown obstacle type {type(obstacle).__name__}")


def _check_disk(x_m, y_m, radius_m, what: str) -> None :
    """ Raises ValueError unless x, y, radius are finite numbers and radius > 0. """
    for name, value in (("x_m", x_m), ("y_m", y_m), ("radius_m", radius_m)) :
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) :
            raise ValueError(f"{what} {name} must be a finite number, got {value!r}")
    if radius_m <= 0 :
        raise ValueError(f"{what} radius_m must be > 0, got {radius_m}")


def _cell_count(length_m: float, cell_m: float, where: str) -> int :
    """ Number of cells along one side. The side must be a whole number of cells. """
    count = round(length_m / cell_m)
    if count < 1 or abs(count * cell_m - length_m) > _CELL_COUNT_TOLERANCE * length_m :
        raise ConfigError(f"{where} ({length_m}) must be a whole number of grid.cell_m ({cell_m}) cells")
    return count


def _boundary_distance(xs, ys, width_m: float, height_m: float) -> np.ndarray :
    """ Distance to the nearest map edge. Negative outside the map. """
    return np.minimum(np.minimum(xs, width_m - xs), np.minimum(ys, height_m - ys))


def _polygon_distance(points, xs, ys) -> np.ndarray :
    """
    Signed distance to a polygon (convex or not). The size is the distance to the nearest edge.
    The sign comes from the even-odd rule: a ray from the point crosses the edges an odd number of times when inside.
    """
    nearest = np.full(np.broadcast(xs, ys).shape, np.inf)
    inside = np.zeros(nearest.shape, dtype=bool)
    n = len(points)
    for i in range(n) :
        ax, ay = points[i]
        bx, by = points[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 == 0 :
            t = 0.0   # repeated vertex: the "edge" is a single point
        else :
            t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / length2, 0.0, 1.0)
        nearest = np.minimum(nearest, np.hypot(xs - (ax + t * dx), ys - (ay + t * dy)))

        if ay != by :   # a horizontal edge never crosses a horizontal ray
            straddles = (ay > ys) != (by > ys)
            x_cross = ax + (ys - ay) * dx / dy
            inside ^= straddles & (xs < x_cross)
    return np.where(inside, -nearest, nearest)
