import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clarke_wright import clarke_wright
from data_loader import generate_medidrone_instance, parse_cvrplib
from problem import calculate_cost, verify_solution

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
BENCHMARKS = ["A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10"]


def _checker_errors_except_fleet(inst, routes):
    """Clarke-Wright does not know K, so 'Too many routes' is allowed here."""
    res = verify_solution(inst, routes)
    return [e for e in res["errors"] if not e.startswith("Too many routes")], res


def test_every_customer_once_and_capacity_respected():
    for name in BENCHMARKS:
        inst = parse_cvrplib(os.path.join(DATA, f"{name}.vrp"))
        errors, _ = _checker_errors_except_fleet(inst, clarke_wright(inst))
        assert errors == [], (name, errors)


def test_medidrone_is_feasible():
    inst = generate_medidrone_instance()
    errors, res = _checker_errors_except_fleet(inst, clarke_wright(inst))
    assert errors == []


def test_never_worse_than_one_route_per_customer():
    for name in BENCHMARKS:
        inst = parse_cvrplib(os.path.join(DATA, f"{name}.vrp"))
        start = sum(2 * inst.dist_matrix[0][i] for i in range(1, inst.n + 1))
        assert calculate_cost(inst, clarke_wright(inst)) <= start


def test_no_profitable_merge_left():
    """At the end no two routes can still be joined end-to-end with a positive saving
    and a feasible load (otherwise the greedy merging stopped too early)."""
    for name in BENCHMARKS:
        inst = parse_cvrplib(os.path.join(DATA, f"{name}.vrp"))
        D, q, Q = inst.dist_matrix, inst.demands, inst.capacity
        routes = clarke_wright(inst)
        for a in range(len(routes)):
            for b in range(a + 1, len(routes)):
                A, B = routes[a], routes[b]
                if sum(q[c] for c in A) + sum(q[c] for c in B) > Q:
                    continue
                for i in (A[0], A[-1]):
                    for j in (B[0], B[-1]):
                        assert D[0][i] + D[0][j] - D[i][j] <= 1e-9, (name, i, j)


def test_known_baseline_costs():
    expected = {"A-n32-k5": 842, "A-n45-k6": 997, "A-n60-k9": 1408, "A-n80-k10": 1840}
    for name, cost in expected.items():
        inst = parse_cvrplib(os.path.join(DATA, f"{name}.vrp"))
        assert calculate_cost(inst, clarke_wright(inst)) == cost
