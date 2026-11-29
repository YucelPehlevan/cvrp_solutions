import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clarke_wright import clarke_wright
from data_loader import parse_cvrplib
from genetic_algo import genetic_algorithm, mutate, order_crossover, split_dp
from problem import calculate_cost, verify_solution

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _inst():
    return parse_cvrplib(os.path.join(DATA, "A-n32-k5.vrp"))


def test_split_is_optimal_for_the_given_order():
    """Split DP must equal the best of all ways to cut the giant tour (brute force)."""
    rng = random.Random(0)
    for name in ["MediDrone-tiny-n7", "MediDrone-tiny-n8", "MediDrone-tiny-n9"]:
        inst = parse_cvrplib(os.path.join(DATA, "tiny", f"{name}.vrp"))
        q, Q = inst.demands, inst.capacity
        for _ in range(20):
            tour = rng.sample(range(1, inst.n + 1), inst.n)
            best = float("inf")
            for mask in range(1 << (len(tour) - 1)):  # every set of cut positions
                routes, cur = [], [tour[0]]
                for k in range(1, len(tour)):
                    if mask >> (k - 1) & 1:
                        routes.append(cur)
                        cur = []
                    cur.append(tour[k])
                routes.append(cur)
                if all(sum(q[c] for c in r) <= Q for r in routes):
                    best = min(best, calculate_cost(inst, routes))
            cost, routes = split_dp(inst, tour)
            assert abs(cost - best) < 1e-9
            assert [c for r in routes for c in r] == tour  # order is kept


def test_operators_return_permutations():
    rng = random.Random(1)
    base = list(range(1, 31))
    for _ in range(200):
        p1, p2 = rng.sample(base, 30), rng.sample(base, 30)
        assert sorted(order_crossover(p1, p2, rng)) == base
        assert sorted(mutate(p1, rng)) == base


def test_result_is_feasible_and_not_worse_than_clarke_wright():
    inst = _inst()
    cw = clarke_wright(inst)
    res = genetic_algorithm(inst, init_routes=cw, time_limit=3, seed=1)
    check = verify_solution(inst, res["routes"])
    assert res["feasible"] and check["ok"], check["errors"]
    assert abs(check["cost"] - res["cost"]) < 1e-6
    assert res["cost"] <= calculate_cost(inst, cw)


def test_same_seed_same_result():
    inst = _inst()
    a = genetic_algorithm(inst, max_gen=20, time_limit=100, seed=7)
    b = genetic_algorithm(inst, max_gen=20, time_limit=100, seed=7)
    assert a["routes"] == b["routes"]
