""" Visit order: which item to collect first, second, ... so the whole tour (home -> items -> home) costs least.

Cost of one leg from stop a to stop b:
    load_aware = False:  metres[a, b]
    load_aware = True:   metres[a, b] * (robot mass + kg already collected) / robot mass
The load on a leg depends only on WHICH items were collected before it, not their order,
so Held-Karp (dynamic programming over sets) stays exact with the load term switched on.

Up to ordering.exact_max_items items: Held-Karp, optimal, O(n^2 2^n) time and O(n 2^n) memory.
Above that: simulated annealing (2-opt, relocate and swap moves, seeded so runs repeat).
"""
from dataclasses import dataclass
import math
import numpy as np
from numba import njit

from walle_planner.config import Config
from walle_planner.costs import CostTable

HELD_KARP = "held_karp"
SIMULATED_ANNEALING = "simulated_annealing"
NO_ITEMS = "no_items"

_SA_TEMPERATURE_SAMPLES = 100   # random moves used to pick the starting temperature


@dataclass(frozen=True)
class Tour :
    item_ids: tuple[str, ...]   # visit order; home is implied at both ends
    cost: float                 # the objective that was minimised (load-weighted metres if load_aware)
    distance_m: float           # plain table distance of the same tour
    method: str                 # HELD_KARP, SIMULATED_ANNEALING or NO_ITEMS
    load_aware: bool


def plan_order(table: CostTable, weights_kg, cfg: Config) -> Tour :
    """
    Best visit order for the items in the table. weights_kg[k] belongs to table.node_ids[k + 1].
    Raises ValueError if the table has an unreachable pair (the planner must drop those items first)
    or the weights don't match the table.
    """
    metres = np.asarray(table.metres, dtype=np.float64)
    weights = np.asarray(weights_kg, dtype=np.float64)
    n = table.size - 1
    if weights.shape != (n,) :
        raise ValueError(f"need {n} item weights for the table, got {weights.shape[0] if weights.ndim == 1 else weights.shape}")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) :
        raise ValueError(f"item weights must be finite and >= 0, got {weights.tolist()}")
    if not np.all(np.isfinite(metres)) :
        i, j = np.argwhere(~np.isfinite(metres))[0]
        raise ValueError(
            f"{table.node_ids[j]!r} can't be reached from {table.node_ids[i]!r}: drop unreachable items before ordering"
        )

    mass = cfg.robot.mass_kg
    load_aware = cfg.ordering.load_aware
    if n == 0 :
        return Tour(item_ids = (), cost = 0.0, distance_m = 0.0, method = NO_ITEMS, load_aware = load_aware)

    if n <= cfg.ordering.exact_max_items :
        order, cost = held_karp(metres, weights, mass, load_aware)
        method = HELD_KARP
    else :
        order, cost = simulated_annealing(
            metres, weights, mass, load_aware,
            iterations = cfg.ordering.sa_iterations_per_item * n,
            restarts = cfg.ordering.sa_restarts,
            seed = cfg.ordering.sa_seed,
            final_temp_ratio = cfg.ordering.sa_final_temp_ratio
        )
        method = SIMULATED_ANNEALING

    return Tour(
        item_ids = tuple(table.node_ids[k + 1] for k in order),
        cost = float(cost),
        distance_m = float(tour_cost(metres, order, weights, mass, False)),
        method = method,
        load_aware = load_aware
    )


def tour_cost(metres: np.ndarray, order, weights: np.ndarray, mass_kg: float, load_aware: bool) -> float :
    """ Cost of home -> order[0] -> ... -> order[-1] -> home. order holds item indices 0..n-1 (table node k + 1). """
    return float(_tour_cost(metres, np.asarray(order, dtype=np.int64), weights, mass_kg, load_aware))


def held_karp(metres: np.ndarray, weights: np.ndarray, mass_kg: float, load_aware: bool) -> tuple[np.ndarray, float] :
    """
    Optimal order by dynamic programming over subsets.
    best[S][j] = cheapest way to leave home, collect exactly the items in set S, and be standing at item j (in S).
    Leg factor for leaving a state that has collected set S: (mass + load(S)) / mass, or 1 when not load-aware.
    Ties are broken by strict < with indices in ascending order, so the answer is repeatable. (At the end,
    an equal-cost tie goes to the tour that finishes at the lowest item index.)
    """
    n = weights.size
    masks = np.arange(1 << n)
    load = np.zeros(1 << n)
    for j in range(n) :
        load += ((masks >> j) & 1) * weights[j]
    factor = (mass_kg + load) / mass_kg if load_aware else np.ones(1 << n)
    order, cost = _held_karp_kernel(metres, factor)
    return (order, float(cost))


def simulated_annealing(metres: np.ndarray, weights: np.ndarray, mass_kg: float, load_aware: bool, *,
                        iterations: int, restarts: int, seed: int, final_temp_ratio: float) -> tuple[np.ndarray, float] :
    """
    Best of `restarts` annealing runs. Run 0 starts from the nearest-neighbour tour, the others from random orders.
    Temperature falls geometrically from T0 to T0 * final_temp_ratio, where T0 is the mean size of a random move.
    Same seed, same answer.
    """
    n = weights.size
    rng = np.random.default_rng(seed)
    best_order, best_cost = None, math.inf
    for run in range(restarts) :
        start = _nearest_neighbour(metres) if run == 0 else rng.permutation(n).astype(np.int64)
        order, cost = _anneal(metres, weights, mass_kg, load_aware, start, iterations, final_temp_ratio, seed + run)
        if cost < best_cost :
            best_order, best_cost = order, cost
    return (best_order, float(best_cost))


def _nearest_neighbour(metres: np.ndarray) -> np.ndarray :
    """ Greedy start: from home, always go to the closest item not yet collected. """
    n = metres.shape[0] - 1
    left = set(range(n))
    order = []
    here = 0
    while left :
        nxt = min(left, key = lambda k : (metres[here, k + 1], k))
        order.append(nxt)
        left.remove(nxt)
        here = nxt + 1
    return np.array(order, dtype=np.int64)


@njit(cache=True)
def _held_karp_kernel(metres, factor) :
    n = metres.shape[0] - 1
    full = (1 << n) - 1
    best = np.full((1 << n, n), np.inf)
    parent = np.full((1 << n, n), -1, dtype=np.int8)
    for j in range(n) :
        best[1 << j, j] = metres[0, j + 1] * factor[0]

    for mask in range(1, full + 1) :
        for j in range(n) :
            if not (mask >> j) & 1 :
                continue
            before = mask ^ (1 << j)
            if before == 0 :
                continue
            leg = factor[before]
            cheapest = np.inf
            came_from = -1
            for i in range(n) :
                if (before >> i) & 1 :
                    cost = best[before, i] + metres[i + 1, j + 1] * leg
                    if cost < cheapest :
                        cheapest = cost
                        came_from = i
            best[mask, j] = cheapest
            parent[mask, j] = came_from

    total = np.inf
    last = -1
    for j in range(n) :
        cost = best[full, j] + metres[j + 1, 0] * factor[full]
        if cost < total :
            total = cost
            last = j

    order = np.empty(n, dtype=np.int64)
    mask = full
    j = last
    for k in range(n - 1, -1, -1) :
        order[k] = j
        previous = parent[mask, j]
        mask = mask ^ (1 << j)
        j = previous
    return order, total


@njit(cache=True)
def _tour_cost(metres, order, weights, mass_kg, load_aware) :
    cost = 0.0
    load = 0.0
    here = 0
    for k in range(order.size) :
        there = order[k] + 1
        leg = (mass_kg + load) / mass_kg if load_aware else 1.0
        cost += metres[here, there] * leg
        load += weights[order[k]]
        here = there
    leg = (mass_kg + load) / mass_kg if load_aware else 1.0
    return cost + metres[here, 0] * leg


@njit(cache=True)
def _random_move(order, out) :
    """ Write a neighbour of `order` into `out`: reverse a segment (2-opt), move one item, or swap two. """
    n = order.size
    for k in range(n) :
        out[k] = order[k]
    i = np.random.randint(n)
    k = np.random.randint(n - 1)
    if k >= i :
        k += 1   # k != i, uniformly
    if i > k :
        i, k = k, i
    kind = np.random.randint(3)
    if kind == 0 :
        for m in range(k - i + 1) :
            out[i + m] = order[k - m]
    elif kind == 1 :
        if np.random.randint(2) == 0 :   # item at i moves forward to k
            for m in range(i, k) :
                out[m] = order[m + 1]
            out[k] = order[i]
        else :                            # item at k moves back to i
            for m in range(i + 1, k + 1) :
                out[m] = order[m - 1]
            out[i] = order[k]
    else :
        out[i] = order[k]
        out[k] = order[i]


@njit(cache=True)
def _anneal(metres, weights, mass_kg, load_aware, start, iterations, final_temp_ratio, seed) :
    np.random.seed(seed)
    current = start.copy()
    current_cost = _tour_cost(metres, current, weights, mass_kg, load_aware)
    best = current.copy()
    best_cost = current_cost
    if current.size < 2 :
        return best, best_cost

    trial = np.empty_like(current)
    total = 0.0
    count = 0
    for _ in range(_SA_TEMPERATURE_SAMPLES) :
        _random_move(current, trial)
        delta = abs(_tour_cost(metres, trial, weights, mass_kg, load_aware) - current_cost)
        if delta > 0 :
            total += delta
            count += 1
    t0 = total / count if count > 0 else 1.0

    for step in range(iterations) :
        temperature = t0 * final_temp_ratio ** (step / max(iterations - 1, 1))
        _random_move(current, trial)
        cost = _tour_cost(metres, trial, weights, mass_kg, load_aware)
        delta = cost - current_cost
        if delta <= 0 or np.random.random() < math.exp(-delta / temperature) :
            for m in range(current.size) :
                current[m] = trial[m]
            current_cost = cost
            if cost < best_cost :
                best_cost = cost
                for m in range(current.size) :
                    best[m] = current[m]
    return best, best_cost
