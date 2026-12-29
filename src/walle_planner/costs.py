""" Cost table: grid distance between every pair of stops (home and each item), around known obstacles. """
from dataclasses import dataclass
import numpy as np

from walle_planner.approach import Approach
from walle_planner.search import GridGraph, distances_from

HOME = "home"


@dataclass(frozen=True, eq=False)   # eq=False: comparing numpy arrays with == is ambiguous
class CostTable :
    """
    node_ids[0] is "home", node_ids[k] for k >= 1 is the k-th item's id.
    cells[k] are the cells that count as "at" node k: the home cell, or an item's approach cells.
    metres[i, j] is the cheapest grid distance from any of node i's cells to any of node j's cells.
    It is 0 on the diagonal, symmetric, and inf when j can't be reached from i.
    distance_maps[k][c] is the grid distance from node k's cells to cell c (inf if unreachable): the Dijkstra
    result the table was read from, kept so waypoints.py can look one stop ahead when choosing an approach cell.

    Set-to-set is an approximation (Option A, decided Dec 29): the robot leaves an item from the cell
    it arrived at, not the best one. waypoints.py computes the real path, so the reported tour cost is exact.
    """
    node_ids: tuple[str, ...]
    cells: tuple[tuple[int, ...], ...]
    metres: np.ndarray
    distance_maps: tuple[np.ndarray, ...] = ()

    @property
    def size(self) -> int :
        return (len(self.node_ids))

    def subset(self, keep: list[int]) -> "CostTable" :
        """ The table for home plus only the nodes in `keep` (node indices >= 1, in the order given). """
        if any(k < 1 or k >= self.size for k in keep) or len(set(keep)) != len(keep) :
            raise ValueError(f"keep must be distinct item node indices 1..{self.size - 1}, got {keep}")
        index = [0] + list(keep)
        metres = self.metres[np.ix_(index, index)].copy()
        metres.setflags(write=False)
        return CostTable(
            node_ids = tuple(self.node_ids[k] for k in index),
            cells = tuple(self.cells[k] for k in index),
            metres = metres,
            distance_maps = tuple(self.distance_maps[k] for k in index) if self.distance_maps else ()
        )


def build_cost_table(graph: GridGraph, home_cell: int, approaches: tuple[Approach, ...]) -> CostTable :
    """ One multi-source Dijkstra per node: home plus every item. Raises SearchError if a cell is blocked. """
    node_ids = (HOME,) + tuple(a.item_id for a in approaches)
    cells = ((int(home_cell),),) + tuple(a.cells for a in approaches)
    n = len(cells)
    targets = [np.asarray(c, dtype=np.int64) for c in cells]

    metres = np.empty((n, n))
    maps = []
    for i in range(n) :
        distance_m, _, _ = distances_from(graph, targets[i])
        distance_m.setflags(write=False)
        maps.append(distance_m)
        for j in range(n) :
            metres[i, j] = distance_m[targets[j]].min()
    np.fill_diagonal(metres, 0.0)
    metres.setflags(write=False)
    return CostTable(node_ids = node_ids, cells = cells, metres = metres, distance_maps = tuple(maps))
