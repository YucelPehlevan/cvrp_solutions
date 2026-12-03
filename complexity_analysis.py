"""Task 6: Empirical asymptotic complexity (log-log slope) & O(1) delta speedup.

Authorship: our own implementation, written by the team; no VRP/metaheuristic
solver library is used. AI tools were used as described in Appendix B of the report.
"""
import csv
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clarke_wright import clarke_wright
from data_loader import generate_medidrone_instance
from genetic_algo import genetic_algorithm
from problem import calculate_cost
from tabu_search import tabu_search


def measure_delta_speedup(n: int = 100, trials: int = 20000) -> float:
    """Compares full O(n) cost recomputation vs O(1) 2-opt/swap delta arithmetic."""
    inst = generate_medidrone_instance(seed=17790, n=n)
    routes = clarke_wright(inst)
    D = inst.dist_matrix

    t0 = time.perf_counter()
    for _ in range(trials):
        calculate_cost(inst, routes)
    full_time = time.perf_counter() - t0

    # Representative O(1) delta evaluation (4 matrix lookups + 3 additions)
    r = routes[0]
    u1, v1 = 0, r[0]
    u2, v2 = r[-1], 0
    acc = 0.0
    t0 = time.perf_counter()
    for _ in range(trials):
        acc += D[u1][u2] + D[v1][v2] - D[u1][v1] - D[u2][v2]
    delta_time = max(time.perf_counter() - t0, 1e-9)
    _ = acc
    return full_time / delta_time


def run_task6():
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    ns = [20, 35, 50, 75, 100, 140]
    rows = []

    for n in ns:
        inst = generate_medidrone_instance(seed=17790 + n, n=n)
        cw = clarke_wright(inst)

        # Measure 10 generations of standard GA (pop_size=40)
        res_ga = genetic_algorithm(inst, init_routes=cw, time_limit=60.0,
                                   max_gen=10, seed=1, pop_size=40, memetic=False)
        ms_per_gen = (res_ga["time"] / max(1, res_ga["generations"])) * 1000.0

        # Measure 100 iterations of Tabu Search
        res_ts = tabu_search(inst, cw, time_limit=60.0, max_iter=100, seed=1)
        ms_per_iter = (res_ts["time"] / max(1, res_ts["iterations"])) * 1000.0

        rows.append({
            "n": n,
            "ga_ms_per_gen": round(ms_per_gen, 4),
            "ts_ms_per_iter": round(ms_per_iter, 4),
        })
        print(f"n={n:3d} | GA: {ms_per_gen:7.3f} ms/gen | TS: {ms_per_iter:7.3f} ms/iter")

    log_n = np.log([r["n"] for r in rows])
    slope_ga, intercept_ga = np.polyfit(log_n, np.log([r["ga_ms_per_gen"] for r in rows]), 1)
    slope_ts, intercept_ts = np.polyfit(log_n, np.log([r["ts_ms_per_iter"] for r in rows]), 1)
    speedup = measure_delta_speedup(n=100)

    print(f"\nEstimated log-log slopes -> GA: {slope_ga:.2f} | TS: {slope_ts:.2f}")
    print(f"O(1) delta vs O(n) full evaluation speedup (n=100): {speedup:.1f}x faster")

    with open("results/task6_complexity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "ga_ms_per_gen", "ts_ms_per_iter"])
        w.writeheader()
        w.writerows(rows)

    # Log-log plot
    fig, ax = plt.subplots(figsize=(7, 5))
    n_arr = np.array([r["n"] for r in rows], dtype=float)
    ga_arr = np.array([r["ga_ms_per_gen"] for r in rows], dtype=float)
    ts_arr = np.array([r["ts_ms_per_iter"] for r in rows], dtype=float)

    ax.loglog(n_arr, ga_arr, "o-", label=f"GA per generation (slope = {slope_ga:.2f})")
    ax.loglog(n_arr, ts_arr, "s-", label=f"Tabu Search per iteration (slope = {slope_ts:.2f})")
    ax.loglog(n_arr, np.exp(intercept_ga) * (n_arr ** slope_ga), "--", alpha=0.5, color="tab:blue")
    ax.loglog(n_arr, np.exp(intercept_ts) * (n_arr ** slope_ts), "--", alpha=0.5, color="tab:orange")

    ax.set_xlabel("Number of customers n (log scale)")
    ax.set_ylabel("Time per iteration / generation [ms] (log scale)")
    ax.set_title(f"Task 6: Empirical Time Complexity (Delta speedup = {speedup:.1f}x at n=100)")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/task6_complexity_loglog.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_task6()