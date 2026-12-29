""" Shortest paths on the grid: 8-connected moves, no corner cutting, Dijkstra from scipy. """
from dataclasses import dataclass
import math
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

from walle_planner.grid import Grid

_NO_PREDECESSOR = -9999   # what scipy puts in the predecessor array for "no previous cell"


class SearchError(ValueError) :
    """ Raised when a search is asked something impossible (blocked start, stale graph, bad cell id). """


@dataclass(frozen=True)
class GridPath :
    cells: tuple[int, ...]   # flat cell ids, start first, goal last
    cost_m: float

    @property
    def start(self) -> int :
        return (self.cells[0])

    @property
    def goal(self) -> int :
        return (self.cells[-1])


class GridGraph :
    """
    The grid's free cells as a weighted graph, one node per cell (node id = flat cell id).
    Blocked cells are still nodes but have no edges.
    Moves: 4 straight (cost cell_m) and 4 diagonal (cost cell_m * sqrt(2)).
    A diagonal move is allowed only if both straight cells beside it are free, so the robot never cuts a corner.
    Build a new one after the grid changes: search functions refuse a stale graph.
    """

    def __init__(self, grid: Grid) :
        self.grid = grid
        self.version = grid.version
        self.matrix = _build_matrix(grid.free, grid.cell_m)

    def is_current(self) -> bool :
        return (self.version == self.grid.version)


def distances_from(graph: GridGraph, sources) -> tuple[np.ndarray, np.ndarray, np.ndarray] :
    """
    Dijkstra from a set of free cells at once (the cost to a cell is from whichever source is closest).
    Returns (distance_m, predecessor, source), each with one entry per cell:
      distance_m[c]  cost from the nearest source to c, inf if unreachable
      predecessor[c] previous cell on that path, -9999 for a source or an unreachable cell
      source[c]      which source the path starts from, -9999 if unreachable
    """
    _check_current(graph)
    sources = _check_cells(graph, sources, "source")
    for cell in sources :
        if not graph.grid.free.flat[cell] :
            raise SearchError(f"source cell {graph.grid.cell_from_id(int(cell))} is blocked")
    distance_m, predecessor, source = dijkstra(
        graph.matrix,
        directed = True,
        indices = sources,
        return_predecessors = True,
        min_only = True
    )
    return (distance_m, predecessor, source)


def reconstruct(predecessor: np.ndarray, target: int) -> tuple[int, ...] :
    """ Cells from the path's source to target, read back through the predecessor array. """
    cells = [int(target)]
    while predecessor[cells[-1]] != _NO_PREDECESSOR :
        cells.append(int(predecessor[cells[-1]]))
        if len(cells) > predecessor.size :
            raise SearchError("predecessor array has a loop")
    cells.reverse()
    return tuple(cells)


def find_path(graph: GridGraph, start: int, goals) -> GridPath | None :
    """
    Cheapest path from start to whichever goal cell is cheapest to reach.
    Returns None when no goal can be reached. Ties go to the goal with the lowest cell id.
    Raises SearchError if start is blocked, the graph is stale, or a cell id is outside the grid.
    """
    _check_current(graph)
    start = int(_check_cells(graph, [start], "start")[0])
    if not graph.grid.free.flat[start] :
        raise SearchError(f"start cell {graph.grid.cell_from_id(start)} is blocked")
    goals = np.unique(_check_cells(graph, goals, "goal"))
    if start in goals :
        return GridPath(cells = (start,), cost_m = 0.0)

    distance_m, predecessor, _ = distances_from(graph, [start])
    goal_costs = distance_m[goals]
    best = int(np.argmin(goal_costs))
    if not math.isfinite(goal_costs[best]) :
        return None
    return GridPath(cells = reconstruct(predecessor, goals[best]), cost_m = float(goal_costs[best]))


def _check_current(graph: GridGraph) -> None :
    if not graph.is_current() :
        raise SearchError(
            f"graph was built from grid version {graph.version} but the grid is now version "
            f"{graph.grid.version}; build a new GridGraph"
        )


def _check_cells(graph: GridGraph, cells, what: str) -> np.ndarray :
    """ Cell ids as an int array. Raises SearchError if empty or outside the grid. """
    array = np.asarray(cells)
    if array.ndim != 1 or array.size == 0 :
        raise SearchError(f"need at least one {what} cell, got {cells!r}")
    if not np.issubdtype(array.dtype, np.integer) :
        raise SearchError(f"{what} cells must be integer ids, got {cells!r}")
    outside = array[(array < 0) | (array >= graph.grid.cell_count)]
    if outside.size :
        raise SearchError(f"{what} cell id {int(outside[0])} is outside the grid (0 to {graph.grid.cell_count - 1})")
    return array.astype(np.int64)


def _build_matrix(free: np.ndarray, cell_m: float) -> csr_matrix :
    """ Sparse adjacency matrix with both directions of every allowed move. """
    ny, nx = free.shape
    ids = np.arange(ny * nx).reshape(ny, nx)
    diagonal_m = cell_m * math.sqrt(2.0)

    # A diagonal step inside a 2 x 2 block is allowed only if all four cells are free (no corner cutting).
    block_free = free[:-1, :-1] & free[:-1, 1:] & free[1:, :-1] & free[1:, 1:]

    moves = (
        (ids[:, :-1], ids[:, 1:], free[:, :-1] & free[:, 1:], cell_m),      # east
        (ids[:-1, :], ids[1:, :], free[:-1, :] & free[1:, :], cell_m),      # north
        (ids[:-1, :-1], ids[1:, 1:], block_free, diagonal_m),               # north-east
        (ids[:-1, 1:], ids[1:, :-1], block_free, diagonal_m),               # north-west
    )
    rows, cols, costs = [], [], []
    for here, there, allowed, cost in moves :
        a = here[allowed]
        b = there[allowed]
        rows += [a, b]
        cols += [b, a]
        costs.append(np.full(2 * a.size, cost))
    matrix = coo_matrix(
        (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))),
        shape = (ny * nx, ny * nx)
    )
    return matrix.tocsr()
