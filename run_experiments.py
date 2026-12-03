"""Task 7: Full experimental protocol (10 seeds, equal time budgets, plots & Wilcoxon test).

Authorship: our own implementation, written by the team; no VRP/metaheuristic
solver library is used. AI tools were used as described in Appendix B of the report.
"""
import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clarke_wright import clarke_wright
from data_loader import generate_medidrone_instance, parse_cvrplib, team_seed
from exact_solver import solve_exact
from genetic_algo import genetic_algorithm
from plotting import plot_solution
from problem import calculate_cost, side, verify_solution
from tabu_search import tabu_search


def wilcoxon_p_value(x, y) -> float:
    """Two-sided Wilcoxon signed-rank p-value (uses scipy if available, else normal approx)."""
    try:
        from scipy.stats import wilcoxon
        if all(abs(a - b) < 1e-9 for a, b in zip(x, y)):
            return 1.0
        return float(wilcoxon(x, y).pvalue)
    except ImportError:
        print("WARNING: scipy is not installed; using the normal approximation for the "
              "Wilcoxon test. Install the requirements for the exact p-values reported.")
        diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-9]
        n = len(diffs)
        if n == 0:
            return 1.0
        ranked = sorted((abs(d), i, 1 if d > 0 else -1) for i, d in enumerate(diffs))
        w_plus = sum((rank + 1) for rank, (_, _, sgn) in enumerate(ranked) if sgn > 0)
        mean_w = n * (n + 1) / 4.0
        std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (w_plus - mean_w) / max(std_w, 1e-9)
        return math.erfc(abs(z) / math.sqrt(2.0))


def count_bosphorus_crossings(inst, routes) -> int:
    """Counts how many routes visit both European and Asian sides (or cross from depot)."""
    crossings = 0
    for r in routes:
        if not r:
            continue
        sides = {side(inst, node) for node in ([0] + list(r) + [0])}
        if len(sides) > 1:
            crossings += 1
    return crossings


def run_all(quick: bool = True):
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    seeds = list(range(1, 11))
    instances = [
        parse_cvrplib("data/A-n32-k5.vrp"),
        parse_cvrplib("data/A-n45-k6.vrp"),
        parse_cvrplib("data/A-n60-k9.vrp"),
        parse_cvrplib("data/A-n80-k10.vrp"),
        generate_medidrone_instance(seed=team_seed(), n=100),
    ]

    raw_rows = []
    summary_rows = []
    wilcoxon_rows = []

    best_medidrone = {"cost": math.inf, "routes": None, "algo": ""}
    conv_a45 = {"GA": None, "TS": None}

    for inst in instances:
        budget = (3.0 if inst.n <= 50 else 5.0) if quick else (30.0 if inst.n <= 50 else 60.0)
        cw_routes = clarke_wright(inst)
        cw_cost = calculate_cost(inst, cw_routes)
        cw_ok = verify_solution(inst, cw_routes)["ok"]
        cw_gap = 100.0 * (cw_cost - inst.bks) / inst.bks if inst.bks else float("nan")

        summary_rows.append({
            "instance": inst.name, "n": inst.n, "algo": "Clarke-Wright",
            "bks": inst.bks or "", "best": round(cw_cost, 2),
            "mean": round(cw_cost, 2), "std": 0.0,
            "gap_best_pct": round(cw_gap, 2) if inst.bks else "",
            "avg_time_s": 0.0, "feasible_runs": f"{int(cw_ok)}/1",
        })

        ga_costs, ts_costs = [], []
        for algo_name in ["Memetic-GA", "Tabu-Search"]:
            costs, times, ok_count = [], [], 0
            for s in seeds:
                if algo_name == "Memetic-GA":
                    res = genetic_algorithm(inst, init_routes=cw_routes,
                                            time_limit=budget, seed=s, memetic=True)
                else:
                    res = tabu_search(inst, cw_routes, time_limit=budget, seed=s)

                chk = verify_solution(inst, res["routes"])
                assert chk["ok"], f"Infeasible solution on {inst.name} ({algo_name}, seed={s}): {chk['errors']}"
                ok_count += int(chk["ok"])
                costs.append(res["cost"])
                times.append(res["time"])

                gap = 100.0 * (res["cost"] - inst.bks) / inst.bks if inst.bks else float("nan")
                raw_rows.append({
                    "instance": inst.name, "algo": algo_name, "seed": s,
                    "cost": round(res["cost"], 4),
                    "gap_pct": round(gap, 4) if inst.bks else "",
                    "time_s": round(res["time"], 3), "feasible": chk["ok"],
                })

                if inst.name == "A-n45-k6" and s == 1:
                    key = "GA" if algo_name == "Memetic-GA" else "TS"
                    conv_a45[key] = (res["history"], budget)

                if inst.name == "MediDrone-100" and res["cost"] < best_medidrone["cost"]:
                    best_medidrone = {"cost": res["cost"], "routes": res["routes"], "algo": algo_name}

            if algo_name == "Memetic-GA":
                ga_costs = costs
            else:
                ts_costs = costs

            best_c = min(costs)
            mean_c = statistics.mean(costs)
            std_c = statistics.stdev(costs) if len(costs) > 1 else 0.0
            gap_best = 100.0 * (best_c - inst.bks) / inst.bks if inst.bks else float("nan")

            summary_rows.append({
                "instance": inst.name, "n": inst.n, "algo": algo_name,
                "bks": inst.bks or "", "best": round(best_c, 2),
                "mean": round(mean_c, 2), "std": round(std_c, 2),
                "gap_best_pct": round(gap_best, 2) if inst.bks else "",
                "avg_time_s": round(statistics.mean(times), 2),
                "feasible_runs": f"{ok_count}/{len(seeds)}",
            })
            print(f"{inst.name:13s} | {algo_name:11s} | Best={best_c:8.2f} | Mean={mean_c:8.2f} | "
                  f"Std={std_c:6.2f} | Gap=" + (f"{gap_best:5.2f}%" if inst.bks else "  n/a (no BKS)"))

        p_val = wilcoxon_p_value(ga_costs, ts_costs)
        wilcoxon_rows.append({"instance": inst.name, "wilcoxon_p_value": round(p_val, 5),
                              "significant_0_05": p_val < 0.05})

    # ---- Tiny instances (n = 7, 8, 9) exact optimum comparison ----
    tiny_rows = []
    for n in (7, 8, 9):
        t_inst = generate_medidrone_instance(seed=team_seed(), n=n)
        t_inst.name = f"MediDrone-tiny-n{n}"
        opt_cost, _ = solve_exact(t_inst)
        cw_t = clarke_wright(t_inst)
        t_budget = 1.0 if quick else 5.0

        ga_hits, ts_hits = 0, 0
        for s in seeds:
            r_ga = genetic_algorithm(t_inst, init_routes=cw_t, time_limit=t_budget, seed=s, memetic=True)
            r_ts = tabu_search(t_inst, cw_t, time_limit=t_budget, seed=s)
            if abs(r_ga["cost"] - opt_cost) < 1e-4:
                ga_hits += 1
            if abs(r_ts["cost"] - opt_cost) < 1e-4:
                ts_hits += 1
        tiny_rows.append({
            "instance": t_inst.name, "exact_opt": round(opt_cost, 4),
            "ga_opt_hits": f"{ga_hits}/10", "ts_opt_hits": f"{ts_hits}/10",
        })
        print(f"{t_inst.name}: Exact={opt_cost:.2f} | GA hits={ga_hits}/10 | TS hits={ts_hits}/10")

    # ---- Save CSV tables ----
    for path, data in [("results/raw_runs.csv", raw_rows),
                       ("results/summary_table.csv", summary_rows),
                       ("results/tiny_benchmark.csv", tiny_rows),
                       ("results/wilcoxon_test.csv", wilcoxon_rows)]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    # ---- Plot 1: Convergence Curve on A-n45-k6 ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, entry in conv_a45.items():
        if entry:
            hist, bgt = entry
            xs = [t for t, _ in hist] + [bgt]
            ys = [c for _, c in hist] + [hist[-1][1]]
            ax.step(xs, ys, where="post", lw=2, label=label)
    ax.axhline(944, color="gray", ls="--", label="BKS (944)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Best Tour Cost")
    ax.set_title("Convergence Curve on A-n45-k6 (Seed = 1)")
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/convergence_A-n45-k6.png", dpi=150)
    plt.close(fig)

    # ---- Plot 2: Best MediDrone-100 Route Map ----
    medi_inst = instances[-1]
    crossings = count_bosphorus_crossings(medi_inst, best_medidrone["routes"])
    title = (f"MediDrone-100 Best Solution ({best_medidrone['algo']}): "
             f"Cost = {best_medidrone['cost']:.2f}, Routes = {len(best_medidrone['routes'])}, "
             f"Bosphorus crossings = {crossings}")
    plot_solution(medi_inst, best_medidrone["routes"], "figures/medidrone_best_routes.png", title=title)
    print(f"\nMediDrone-100 Bosphorus crossings in best solution: {crossings}/{len(best_medidrone['routes'])}")

    # ---- Plot 3: Parameter Sensitivity Study (Tabu Tenure & GA Mutation Rate) ----
    inst_sens = instances[1]  # A-n45-k6
    cw_sens = clarke_wright(inst_sens)
    s_budget = 2.0 if quick else 10.0

    tenures = [(3, 6), (5, 12), (8, 18), (15, 25), (25, 40)]
    ts_gaps = []
    for tr in tenures:
        vals = [tabu_search(inst_sens, cw_sens, time_limit=s_budget, seed=s, tenure_range=tr)["cost"]
                for s in (1, 2, 3)]
        ts_gaps.append(100.0 * (statistics.mean(vals) - inst_sens.bks) / inst_sens.bks)

    mut_rates = [0.05, 0.15, 0.30, 0.50, 0.75]
    ga_gaps = []
    for mr in mut_rates:
        vals = [genetic_algorithm(inst_sens, init_routes=cw_sens, time_limit=s_budget,
                                  seed=s, mutation_rate=mr, memetic=True)["cost"]
                for s in (1, 2, 3)]
        ga_gaps.append(100.0 * (statistics.mean(vals) - inst_sens.bks) / inst_sens.bks)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot([f"{a}-{b}" for a, b in tenures], ts_gaps, "o-", color="tab:orange")
    ax1.set_title("Tabu Search: Tenure Range vs. Mean Gap (%)")
    ax1.set_xlabel("Tabu Tenure Range")
    ax1.set_ylabel("Mean Gap to BKS (%)")
    ax1.grid(True, ls=":", alpha=0.6)

    ax2.plot([str(m) for m in mut_rates], ga_gaps, "s-", color="tab:blue")
    ax2.set_title("Memetic GA: Mutation Rate vs. Mean Gap (%)")
    ax2.set_xlabel("Mutation Rate")
    ax2.set_ylabel("Mean Gap to BKS (%)")
    ax2.grid(True, ls=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig("figures/sensitivity_study.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run full 30s/60s time budgets (10 seeds)")
    args = parser.parse_args()
    run_all(quick=not args.full)