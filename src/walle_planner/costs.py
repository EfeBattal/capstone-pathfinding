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

    Set-to-set is an approximation (Option A, decided Dec 29): the robot leaves an item from the cell
    it arrived at, not the best one. waypoints.py computes the real path, so the reported tour cost is exact.
    """
    node_ids: tuple[str, ...]
    cells: tuple[tuple[int, ...], ...]
    metres: np.ndarray

    @property
    def size(self) -> int :
        return (len(self.node_ids))


def build_cost_table(graph: GridGraph, home_cell: int, approaches: tuple[Approach, ...]) -> CostTable :
    """ One multi-source Dijkstra per node: home plus every item. Raises SearchError if a cell is blocked. """
    node_ids = (HOME,) + tuple(a.item_id for a in approaches)
    cells = ((int(home_cell),),) + tuple(a.cells for a in approaches)
    n = len(cells)
    targets = [np.asarray(c, dtype=np.int64) for c in cells]

    metres = np.empty((n, n))
    for i in range(n) :
        distance_m, _, _ = distances_from(graph, targets[i])
        for j in range(n) :
            metres[i, j] = distance_m[targets[j]].min()
    np.fill_diagonal(metres, 0.0)
    metres.setflags(write=False)
    return CostTable(node_ids = node_ids, cells = cells, metres = metres)
