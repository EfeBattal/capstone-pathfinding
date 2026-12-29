"""Tests for walle_planner.ordering: Held-Karp, simulated annealing, and the load toggle.

Tables are built directly (no grid) from points, so the expected answers can be
checked by hand or by brute force over every order.
"""

import itertools
import math
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from walle_planner.config import config_from_dict
from walle_planner.costs import HOME, CostTable
from walle_planner.ordering import (
    HELD_KARP,
    NO_ITEMS,
    SIMULATED_ANNEALING,
    Tour,
    held_karp,
    plan_order,
    simulated_annealing,
    tour_cost,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


def make_config(mass=50.0, load_aware=True, exact_max_items=17):
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    data["robot"]["mass_kg"] = mass
    data["ordering"].update(load_aware=load_aware, exact_max_items=exact_max_items)
    return config_from_dict(data)


def table_from_metres(metres) -> CostTable:
    metres = np.asarray(metres, dtype=float)
    n = metres.shape[0] - 1
    return CostTable(
        node_ids=(HOME,) + tuple(f"i{k}" for k in range(n)),
        cells=tuple((k,) for k in range(n + 1)),
        metres=metres,
    )


def random_instance(n, seed):
    """Home plus n items at random points in a 50 x 50 m area; straight-line distances; random weights."""
    rng = random.Random(seed)
    points = [(rng.uniform(0, 50), rng.uniform(0, 50)) for _ in range(n + 1)]
    metres = np.array([[math.dist(a, b) for b in points] for a in points])
    weights = np.array([rng.uniform(0.0, 0.5) for _ in range(n)])
    return metres, weights


def brute_force(metres, weights, mass, load_aware):
    """Plain Python: try every order. Independent of ordering.py."""
    n = len(weights)
    best_cost, best_order = math.inf, None
    for order in itertools.permutations(range(n)):
        cost, load, here = 0.0, 0.0, 0
        for k in order:
            cost += metres[here][k + 1] * ((mass + load) / mass if load_aware else 1.0)
            load += weights[k]
            here = k + 1
        cost += metres[here][0] * ((mass + load) / mass if load_aware else 1.0)
        if cost < best_cost - 1e-12:
            best_cost, best_order = cost, order
    return best_order, best_cost


# The triangle used in several tests: home, A (i0) and B (i1) are all 1 m apart. A weighs nothing, B 10 kg.
TRIANGLE = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
TRIANGLE_WEIGHTS = np.array([0.0, 10.0])


# --- tour cost by hand -----------------------------------------------------------


def test_tour_cost_by_hand_with_a_1_kg_robot():
    # Robot mass 1 kg so the load matters a lot. Legs carry (1 + load) / 1.
    #   A first: home->A 1*1, A->B 1*1,  B->home 1*11 = 13
    #   B first: home->B 1*1, B->A 1*11, A->home 1*11 = 23
    metres = np.array(TRIANGLE, dtype=float)
    assert tour_cost(metres, [0, 1], TRIANGLE_WEIGHTS, 1.0, True) == pytest.approx(13.0)
    assert tour_cost(metres, [1, 0], TRIANGLE_WEIGHTS, 1.0, True) == pytest.approx(23.0)
    assert tour_cost(metres, [0, 1], TRIANGLE_WEIGHTS, 1.0, False) == pytest.approx(3.0)


def test_load_aware_collects_the_heavy_item_last():
    tour = plan_order(table_from_metres(TRIANGLE), TRIANGLE_WEIGHTS, make_config(mass=1.0))
    assert tour.item_ids == ("i0", "i1")  # light A first, heavy B last
    assert tour.cost == pytest.approx(13.0)
    assert tour.distance_m == pytest.approx(3.0)
    assert tour.load_aware is True


def test_load_blind_ignores_weight():
    # Both orders cost 3. Held-Karp breaks the tie at the LAST stop, which goes to the lowest index:
    # it ends at A (i0), so the order is B, A -- the opposite of the load-aware answer above.
    # Same table, same weights, different order: the toggle really changes the plan.
    tour = plan_order(table_from_metres(TRIANGLE), TRIANGLE_WEIGHTS, make_config(mass=1.0, load_aware=False))
    assert tour.cost == pytest.approx(3.0)
    assert tour.cost == tour.distance_m
    assert tour.item_ids == ("i1", "i0")
    assert tour.load_aware is False


def test_real_mass_load_effect_is_under_one_percent():
    # 10 items of 0.05 kg on a 50 kg robot: every leg factor is between 1.000 and 1.01, so the
    # load-aware optimum costs at most 1 % more than the load-blind one.
    metres, _ = random_instance(10, seed=3)
    weights = np.full(10, 0.05)
    aware = plan_order(table_from_metres(metres), weights, make_config(load_aware=True))
    blind = plan_order(table_from_metres(metres), weights, make_config(load_aware=False))
    assert aware.cost >= blind.cost
    assert aware.cost <= blind.cost * 1.01


# --- Held-Karp against brute force --------------------------------------------------


@pytest.mark.parametrize("n", range(1, 9))
@pytest.mark.parametrize("load_aware", [True, False])
def test_held_karp_matches_brute_force(n, load_aware):
    for seed in range(3):
        metres, weights = random_instance(n, seed=100 * n + seed)
        weights = weights * 40  # heavy enough (up to 20 kg) that the load term can change the order
        order, cost = held_karp(metres, weights, 50.0, load_aware)
        _, expected = brute_force(metres, weights, 50.0, load_aware)
        assert cost == pytest.approx(expected)
        assert sorted(order.tolist()) == list(range(n))  # every item exactly once
        assert tour_cost(metres, order, weights, 50.0, load_aware) == pytest.approx(cost)


def test_held_karp_handles_one_item():
    order, cost = held_karp(np.array([[0, 3.0], [4.0, 0]]), np.array([0.2]), 50.0, False)
    assert order.tolist() == [0]
    assert cost == pytest.approx(7.0)


def test_held_karp_on_an_asymmetric_table():
    # Not needed for grid tables (they're symmetric), but the DP must not assume symmetry.
    rng = np.random.default_rng(5)
    metres = rng.uniform(1, 10, size=(7, 7))
    np.fill_diagonal(metres, 0)
    weights = rng.uniform(0, 5, size=6)
    _, cost = held_karp(metres, weights, 10.0, True)
    _, expected = brute_force(metres, weights, 10.0, True)
    assert cost == pytest.approx(expected)


# --- simulated annealing --------------------------------------------------------------


@pytest.mark.parametrize("n", [5, 8, 10, 12])
def test_annealing_finds_the_optimum_on_small_instances(n):
    cfg = make_config()
    metres, weights = random_instance(n, seed=n)
    _, exact = held_karp(metres, weights, 50.0, True)
    order, cost = simulated_annealing(
        metres, weights, 50.0, True,
        iterations=cfg.ordering.sa_iterations_per_item * n,
        restarts=cfg.ordering.sa_restarts,
        seed=cfg.ordering.sa_seed,
        final_temp_ratio=cfg.ordering.sa_final_temp_ratio,
    )
    assert sorted(order.tolist()) == list(range(n))
    assert cost >= exact - 1e-9
    assert cost <= exact * 1.005  # within 0.5 % of optimal


def test_annealing_is_repeatable():
    metres, weights = random_instance(25, seed=1)
    kwargs = dict(iterations=20_000, restarts=2, seed=7, final_temp_ratio=0.001)
    a = simulated_annealing(metres, weights, 50.0, True, **kwargs)
    b = simulated_annealing(metres, weights, 50.0, True, **kwargs)
    assert a[0].tolist() == b[0].tolist()
    assert a[1] == b[1]


def test_annealing_beats_nearest_neighbour_on_a_large_instance():
    metres, weights = random_instance(40, seed=2)
    order, cost = simulated_annealing(metres, weights, 50.0, False, iterations=160_000, restarts=4, seed=0,
                                      final_temp_ratio=0.001)
    # Nearest neighbour, written out here independently.
    left, here, nn = set(range(40)), 0, []
    while left:
        k = min(left, key=lambda k: (metres[here][k + 1], k))
        nn.append(k)
        left.remove(k)
        here = k + 1
    assert sorted(order.tolist()) == list(range(40))
    assert cost < tour_cost(metres, nn, weights, 50.0, False)


# --- plan_order ----------------------------------------------------------------------


def test_plan_order_uses_held_karp_up_to_the_limit_and_annealing_above():
    metres, weights = random_instance(6, seed=9)
    table = table_from_metres(metres)
    assert plan_order(table, weights, make_config(exact_max_items=6)).method == HELD_KARP
    tour = plan_order(table, weights, make_config(exact_max_items=5))
    assert tour.method == SIMULATED_ANNEALING
    assert isinstance(tour, Tour)
    assert sorted(tour.item_ids) == sorted(table.node_ids[1:])


def test_plan_order_with_no_items():
    tour = plan_order(table_from_metres([[0.0]]), [], make_config())
    assert tour == Tour(item_ids=(), cost=0.0, distance_m=0.0, method=NO_ITEMS, load_aware=True)


def test_plan_order_names_unreachable_pair():
    table = table_from_metres([[0, 1, math.inf], [1, 0, math.inf], [math.inf, math.inf, 0]])
    with pytest.raises(ValueError, match="'i1' can't be reached from 'home'"):
        plan_order(table, [0.1, 0.1], make_config())


@pytest.mark.parametrize("weights", [[0.1], [0.1, 0.2, 0.3], [0.1, -0.2], [0.1, float("nan")]])
def test_plan_order_rejects_bad_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        plan_order(table_from_metres(TRIANGLE), weights, make_config())


def test_distance_is_the_plain_length_of_the_chosen_tour():
    metres, weights = random_instance(7, seed=4)
    tour = plan_order(table_from_metres(metres), weights * 40, make_config())
    index = {f"i{k}": k for k in range(7)}
    order = [index[i] for i in tour.item_ids]
    assert tour.distance_m == pytest.approx(tour_cost(metres, order, weights, 50.0, False))
    assert tour.cost == pytest.approx(tour_cost(metres, order, weights * 40, 50.0, True))
