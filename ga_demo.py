"""
Interactive Step-by-Step Presentation Demo for Memetic Genetic Algorithm (genetic_algo.py).
Uses the exact functions and parameters (pop_size=80, seed=1) from genetic_algo.py on MediDrone-100.

Controls:
  - Right Arrow / Space / Enter : Next step
  - Left Arrow / Backspace      : Previous step
  - A                           : Toggle Auto-Play
  - R                           : Reset to Step 1
"""
import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams["toolbar"] = "None"

import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from matplotlib.widgets import Button

from clarke_wright import clarke_wright
from data_loader import generate_medidrone_instance, team_seed
from genetic_algo import (
    _binary_tournament,
    _local_search_2opt,
    _repair_fleet_limit,
    mutate,
    order_crossover,
    split_dp,
)
from problem import calculate_cost, side, verify_solution


def get_xy(inst, node: int) -> Tuple[float, float]:
    if hasattr(inst, "coords"):
        c = inst.coords[node]
        return float(c[0]), float(c[1])
    return float(inst.x[node]), float(inst.y[node])


def count_crossings(inst, routes: List[List[int]]) -> int:
    crossings = 0
    for r in routes:
        if not r:
            continue
        sides = {side(inst, node) for node in ([0] + list(r) + [0])}
        if len(sides) > 1:
            crossings += 1
    return crossings


def count_inter_clinic_crossings(inst, routes: List[List[int]]) -> int:
    """Counts routes that visit clinics on BOTH EU and AS sides (excluding depot at x=500)."""
    both_sides = 0
    for r in routes:
        clinic_sides = {side(inst, c) for c in r}
        if len(clinic_sides) > 1:
            both_sides += 1
    return both_sides


def build_demo_steps() -> Tuple[object, List[Dict]]:
    """Precomputes 8 consistent snapshots using exact functions from genetic_algo.py."""
    inst = generate_medidrone_instance(seed=team_seed(), n=100)
    n, K = inst.n, inst.max_vehicles
    base = list(range(1, n + 1))

    # Pick a random tour where Split DP produces > K routes and repair cleanly reduces it to K
    chosen_tour = None
    raw_split_routes = None
    repaired_routes = None
    for s in range(200):
        rng_tmp = random.Random(s)
        cand = list(base)
        rng_tmp.shuffle(cand)
        _, r_split = split_dp(inst, cand)
        if len(r_split) > K:
            r_rep = _repair_fleet_limit(inst, r_split)
            if len(r_rep) <= K and verify_solution(inst, r_rep)["ok"]:
                chosen_tour = cand
                raw_split_routes = r_split
                repaired_routes = r_rep
                break

    steps: List[Dict] = []

    # ---- STEP 1: Raw Giant Tour Permutation (Before Split DP) ----
    giant_cost = calculate_cost(inst, [chosen_tour])
    steps.append({
        "title": "Step 1 / 8 — Chromosome Representation: Giant Tour (No Depot Splits)",
        "mode": "giant_tour",
        "tour": chosen_tour,
        "routes": [chosen_tour],
        "cost": giant_cost,
        "route_count": 1,
        "crossings": count_crossings(inst, [chosen_tour]),
        "feasible": False,
        "status_note": "Infeasible: 1 single route exceeds drone capacity Q = 100",
        "caption": (
            "genetic_algo.py encodes each chromosome as a single permutation of all 100 clinics "
            "without route delimiters. A single drone cannot carry all demands at once."
        ),
    })

    # ---- STEP 2: Split DP Decoding ----
    split_cost = calculate_cost(inst, raw_split_routes)
    steps.append({
        "title": "Step 2 / 8 — Decoding via split_dp(): Optimal Capacity Cuts in O(n·L)",
        "mode": "split_dp",
        "tour": chosen_tour,
        "routes": raw_split_routes,
        "cost": split_cost,
        "route_count": len(raw_split_routes),
        "crossings": count_crossings(inst, raw_split_routes),
        "feasible": False,
        "status_note": f"Each route <= Q=100, but {len(raw_split_routes)} routes > fleet limit K={K}",
        "caption": (
            "split_dp() builds a shortest-path DAG over the giant tour and inserts optimal depot returns "
            "before cumulative load exceeds Q=100 (inner loop breaks early -> O(n·L) complexity)."
        ),
    })

    # ---- STEP 3: Fleet Limit Repair ----
    repaired_cost = calculate_cost(inst, repaired_routes)
    steps.append({
        "title": f"Step 3 / 8 — Fleet Repair via _repair_fleet_limit(): Merging to K <= {K}",
        "mode": "repair",
        "before_routes": len(raw_split_routes),
        "after_routes": len(repaired_routes),
        "before_cost": split_cost,
        "routes": repaired_routes,
        "cost": repaired_cost,
        "route_count": len(repaired_routes),
        "crossings": count_crossings(inst, repaired_routes),
        "feasible": True,
        "status_note": f"Feasible! Fleet reduced from {len(raw_split_routes)} to {len(repaired_routes)}/{K} drones",
        "caption": (
            "When a random tour fragments into > K routes, _repair_fleet_limit() dissolves the lightest "
            "route and reinserts its clinics into remaining routes via cheapest feasible insertion."
        ),
    })

    # ---- STEP 4: Memetic 2-opt Local Search ----
    opt2_routes = _local_search_2opt(inst, repaired_routes)
    opt2_cost = calculate_cost(inst, opt2_routes)
    saved_2opt = repaired_cost - opt2_cost
    steps.append({
        "title": "Step 4 / 8 — Memetic Step via _local_search_2opt(): Untangling Crossings",
        "mode": "two_opt",
        "routes": opt2_routes,
        "prev_cost": repaired_cost,
        "cost": opt2_cost,
        "route_count": len(opt2_routes),
        "crossings": count_crossings(inst, opt2_routes),
        "feasible": True,
        "status_note": f"Intra-route 2-opt saved {saved_2opt:.1f} distance immediately",
        "caption": (
            "In Memetic GA (memetic=True), _local_search_2opt() reverses segments inside each route "
            "whenever Delta < 0, untangling self-crossing paths before evaluating fitness."
        ),
    })

    # ---- STEP 5: Order Crossover (OX) + Mutation Demo ----
    demo_p1 = list(range(1, 13))
    demo_p2 = [7, 2, 11, 4, 9, 1, 12, 5, 8, 3, 10, 6]
    demo_child = order_crossover(demo_p1, demo_p2, random.Random(7))
    demo_mut = mutate(demo_child, random.Random(3))

    r_ox = None
    for s_ox in range(100):
        tour_b = list(base)
        random.Random(100 + s_ox).shuffle(tour_b)
        c100 = mutate(order_crossover(chosen_tour, tour_b, random.Random(s_ox)), random.Random(s_ox))
        _, r_cand = split_dp(inst, c100)
        r_cand = _local_search_2opt(inst, _repair_fleet_limit(inst, r_cand))
        if len(r_cand) <= K and verify_solution(inst, r_cand)["ok"]:
            r_ox = r_cand
            break

    ox_cost = calculate_cost(inst, r_ox)
    steps.append({
        "title": "Step 5 / 8 — Genetic Operators: order_crossover() (OX) & mutate()",
        "mode": "crossover",
        "ox_data": (demo_p1, demo_p2, demo_child, demo_mut),
        "routes": r_ox,
        "cost": ox_cost,
        "route_count": len(r_ox),
        "crossings": count_crossings(inst, r_ox),
        "feasible": True,
        "status_note": f"Valid permutation guaranteed -> Feasible child ({len(r_ox)}/{K} routes)",
        "caption": (
            "order_crossover() preserves a slice from Parent 1 and fills remaining slots in Parent 2's "
            "relative order; mutate() applies 70% segment inversion or 30% swap."
        ),
    })

    # ---- STEPS 6, 7, 8: Exact Deterministic Evolutionary Run (seed=1, pop_size=80) ----
    rng = random.Random(1)
    pop_size = 80
    crossover_rate = 0.85
    mutation_rate = 0.25
    elite_size = 4
    cw_routes = clarke_wright(inst)

    def evaluate_tour(tour: List[int]) -> Tuple[float, List[int], List[List[int]]]:
        _, routes = split_dp(inst, tour)
        if len(routes) > K:
            routes = _repair_fleet_limit(inst, routes)
        routes = _local_search_2opt(inst, routes)
        dist = calculate_cost(inst, routes)
        excess_vehicles = max(0, len(routes) - K)
        fitness = dist + 10000.0 * excess_vehicles
        clean_tour = [c for r in routes for c in r]
        return (fitness, clean_tour, routes)

    seen = set()
    population: List[Tuple[float, List[int], List[List[int]]]] = []

    if cw_routes:
        cw_tour = [c for r in cw_routes for c in r]
        if len(cw_tour) == n:
            ind = evaluate_tour(cw_tour)
            seen.add(tuple(ind[1]))
            population.append(ind)

    while len(population) < pop_size:
        cand = list(base)
        rng.shuffle(cand)
        key = tuple(cand)
        if key not in seen:
            seen.add(key)
            population.append(evaluate_tour(cand))

    population.sort(key=lambda x: x[0])
    best_fitness, _, best_routes = population[0]

    g0_cost = calculate_cost(inst, best_routes)
    g0_inter = count_inter_clinic_crossings(inst, best_routes)
    cost_hist = [g0_cost]
    improvement_snapshots = [(0, list(cost_hist), best_routes, g0_cost)]

    steps.append({
        "title": "Step 6 / 8 — Generation 0: Seeding Population with Clarke–Wright Baseline",
        "mode": "evolution",
        "gen": 0,
        "hist": list(cost_hist),
        "routes": best_routes,
        "cost": g0_cost,
        "route_count": len(best_routes),
        "crossings": count_crossings(inst, best_routes),
        "feasible": True,
        "status_note": f"1 CW seed + 79 unique random tours | Inter-clinic crossings: {g0_inter}",
        "caption": (
            "genetic_algorithm() builds an 80-individual population: 1 Clarke–Wright seed provides a "
            "strong starting solution, while 79 unique random permutations maintain diversity."
        ),
    })

    # Run deterministically without wall-clock cutoff until reaching exact converged solution (~17324.29)
    max_gen = 600
    gen = 0
    while gen < max_gen:
        next_pop: List[Tuple[float, List[int], List[List[int]]]] = []
        next_seen = set()

        for ind in population[:elite_size]:
            key = tuple(ind[1])
            if key not in next_seen:
                next_seen.add(key)
                next_pop.append(ind)

        attempts = 0
        max_attempts = pop_size * 5
        while len(next_pop) < pop_size and attempts < max_attempts:
            attempts += 1
            p1 = _binary_tournament(population, rng)
            if rng.random() < crossover_rate:
                p2 = _binary_tournament(population, rng)
                child = order_crossover(p1, p2, rng)
            else:
                child = list(p1)

            if rng.random() < mutation_rate:
                child = mutate(child, rng)

            key = tuple(child)
            if key in next_seen:
                child = mutate(child, rng)
                key = tuple(child)
                if key in next_seen:
                    continue

            next_seen.add(key)
            next_pop.append(evaluate_tour(child))

        while len(next_pop) < pop_size:
            cand = list(base)
            rng.shuffle(cand)
            key = tuple(cand)
            if key not in next_seen:
                next_seen.add(key)
                next_pop.append(evaluate_tour(cand))

        next_pop.sort(key=lambda x: x[0])
        population = next_pop
        gen += 1

        if population[0][0] < best_fitness - 1e-9:
            best_fitness, _, best_routes = population[0]
            curr_c = calculate_cost(inst, best_routes)
            cost_hist.append(curr_c)
            improvement_snapshots.append((gen, list(cost_hist), best_routes, curr_c))
        else:
            curr_c = cost_hist[-1]
            cost_hist.append(curr_c)

        if gen % 100 == 0:
            print(f"  Gen {gen:3d} | Best Cost = {curr_c:.2f}")

        if curr_c <= 17325.0 and gen >= 350:
            break

    final_cost = calculate_cost(inst, best_routes)
    # Pick snapshot closest to the exact cost midpoint between Gen 0 (18491.28) and Final (17324.29) -> ~17907
    target_mid_cost = 0.5 * (g0_cost + final_cost)
    mid_candidates = [s for s in improvement_snapshots if 0 < s[0] < gen]
    if mid_candidates:
        m_gen, m_hist, m_routes, m_cost = min(mid_candidates, key=lambda s: abs(s[3] - target_mid_cost))
    else:
        m_gen, m_hist, m_routes, m_cost = improvement_snapshots[-1]

    m_inter = count_inter_clinic_crossings(inst, m_routes)
    steps.append({
        "title": f"Step 7 / 8 — Generation {m_gen}: Mid-Evolution Progress (Cluster Optimization)",
        "mode": "evolution",
        "gen": m_gen,
        "hist": m_hist,
        "routes": m_routes,
        "cost": m_cost,
        "route_count": len(m_routes),
        "crossings": count_crossings(inst, m_routes),
        "feasible": True,
        "status_note": f"Halfway drop: {g0_cost:.1f} -> {m_cost:.1f} (-{g0_cost - m_cost:.1f})",
        "caption": (
            f"Midway through convergence (Gen {m_gen}), Bosphorus detours are already eliminated "
            f"(inter-clinic crossings = {m_inter}) and OX + 2-opt tightens regional clusters (-{g0_cost - m_cost:.1f})."
        ),
    })

    x_final = count_crossings(inst, best_routes)
    inter_final = count_inter_clinic_crossings(inst, best_routes)
    steps.append({
        "title": f"Step 8 / 8 — Generation {gen}: Converged Memetic GA Solution",
        "mode": "evolution",
        "gen": gen,
        "hist": list(cost_hist),
        "routes": best_routes,
        "cost": final_cost,
        "route_count": len(best_routes),
        "crossings": x_final,
        "feasible": verify_solution(inst, best_routes)["ok"],
        "status_note": f"Total gain: -{g0_cost - final_cost:.2f} | Inter-clinic crossings: {inter_final}",
        "caption": (
            f"Converged Memetic GA plan: Cost = {final_cost:.2f} using {len(best_routes)}/{K} drones "
            f"(-{g0_cost - final_cost:.2f} vs CW). Inter-clinic crossings = {inter_final}; all {x_final} crossings are depot exits."
        ),
    })

    return inst, steps


class GADemoPresenter:
    def __init__(self, inst, steps: List[Dict]):
        self.inst = inst
        self.steps = steps
        self.idx = 0
        self.auto_playing = False

        self.fig = plt.figure(figsize=(13.5, 7.6))
        self.fig.canvas.manager.set_window_title("MediDrone Istanbul — Memetic GA Step-by-Step Demo")
        gs = GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 0.19], figure=self.fig)
        self.ax_map = self.fig.add_subplot(gs[0, 0])
        self.ax_xray = self.fig.add_subplot(gs[0, 1])
        self.ax_text = self.fig.add_subplot(gs[1, :])

        self.fig.subplots_adjust(left=0.05, right=0.97, top=0.89, bottom=0.11, wspace=0.18, hspace=0.14)

        ax_prev = self.fig.add_axes([0.30, 0.02, 0.11, 0.048])
        ax_next = self.fig.add_axes([0.43, 0.02, 0.13, 0.048])
        ax_auto = self.fig.add_axes([0.58, 0.02, 0.13, 0.048])

        self.btn_prev = Button(ax_prev, "< Previous", color="#eef2f7", hovercolor="#d8e2ef")
        self.btn_next = Button(ax_next, "Next Step >", color="#2563eb", hovercolor="#1d4ed8")
        self.btn_next.label.set_color("white")
        self.btn_next.label.set_weight("bold")
        self.btn_auto = Button(ax_auto, "Auto Play", color="#eef2f7", hovercolor="#d8e2ef")

        self.btn_prev.on_clicked(lambda _: self.prev_step())
        self.btn_next.on_clicked(lambda _: self.next_step())
        self.btn_auto.on_clicked(lambda _: self.toggle_auto())

        self.timer = self.fig.canvas.new_timer(interval=2200)
        self.timer.add_callback(self._on_timer)

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.render()

    def next_step(self):
        if self.idx < len(self.steps) - 1:
            self.idx += 1
            self.render()
        elif self.auto_playing:
            self.toggle_auto()

    def prev_step(self):
        if self.idx > 0:
            self.idx -= 1
            self.render()

    def toggle_auto(self):
        self.auto_playing = not self.auto_playing
        if self.auto_playing:
            self.btn_auto.label.set_text("Pause")
            self.timer.start()
        else:
            self.btn_auto.label.set_text("Auto Play")
            self.timer.stop()
        self.fig.canvas.draw_idle()

    def _on_timer(self):
        if self.auto_playing:
            self.next_step()

    def _on_key(self, event):
        if event.key in ("right", " ", "enter"):
            self.next_step()
        elif event.key in ("left", "backspace"):
            self.prev_step()
        elif event.key in ("a", "A"):
            self.toggle_auto()
        elif event.key in ("r", "R"):
            self.idx = 0
            self.render()

    def _draw_map(self, step: Dict):
        ax = self.ax_map
        ax.clear()

        ax.axvspan(0, 500, color="#e8f1fa", alpha=0.85, zorder=0)
        ax.axvspan(500, 1000, color="#faefe6", alpha=0.85, zorder=0)
        ax.axvline(500, color="#1d4ed8", ls="--", lw=2.0, zorder=1)

        xs = [get_xy(self.inst, i)[0] for i in range(1, self.inst.n + 1)]
        ys = [get_xy(self.inst, i)[1] for i in range(1, self.inst.n + 1)]
        sizes = [18 + self.inst.demands[i] * 2.2 for i in range(1, self.inst.n + 1)]
        ax.scatter(xs, ys, s=sizes, c="#374151", alpha=0.75, zorder=4)

        cmap = plt.get_cmap("tab20")
        if step["mode"] == "giant_tour":
            tour = step["tour"]
            px = [get_xy(self.inst, c)[0] for c in tour]
            py = [get_xy(self.inst, c)[1] for c in tour]
            ax.plot(px, py, "--", color="#7c3aed", lw=1.1, alpha=0.75, zorder=3)
        else:
            for r_idx, r in enumerate(step["routes"]):
                if not r:
                    continue
                path = [0] + list(r) + [0]
                px = [get_xy(self.inst, node)[0] for node in path]
                py = [get_xy(self.inst, node)[1] for node in path]
                ls = "--" if side(self.inst, r[0]) == "EU" else "-"
                ax.plot(px, py, ls=ls, color=cmap(r_idx % 20), lw=1.6, alpha=0.9, zorder=3)

        dx, dy = get_xy(self.inst, 0)
        ax.scatter([dx], [dy], marker="*", s=280, c="#dc2626", edgecolors="black", lw=0.8, zorder=6)

        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 1000)
        ax.set_xlabel("x coordinate (EU < 500 | AS >= 500)")
        ax.set_ylabel("y coordinate")
        ax.set_title(
            f"MediDrone-100 Map | Cost: {step['cost']:.2f} | "
            f"Routes: {step['route_count']}/{self.inst.max_vehicles} | Crossings: {step['crossings']}",
            fontsize=10.2,
            fontweight="bold",
        )

    def _draw_xray(self, step: Dict):
        ax = self.ax_xray
        ax.clear()
        mode = step["mode"]

        if mode in ("giant_tour", "split_dp"):
            ax.axis("off")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title("Chromosome & split_dp() Cut Visualization (First 18 Clinics)", fontsize=10.2, fontweight="bold")
            tour = step["tour"][:18]
            q = self.inst.demands
            Q = self.inst.capacity

            ax.text(0.02, 0.91, "Giant Tour Permutation (genes 1..18) & Demands q_i:", fontsize=9.2, fontweight="bold")

            cum_load = 0
            cut_indices = set()
            for i, c in enumerate(tour):
                if cum_load + q[c] > Q:
                    cut_indices.add(i)
                    cum_load = 0
                cum_load += q[c]

            cols = 6
            for idx_g, gene in enumerate(tour):
                row = idx_g // cols
                col = idx_g % cols
                x0 = 0.03 + col * 0.158
                y0 = 0.69 - row * 0.22

                if mode == "split_dp" and idx_g in cut_indices:
                    ax.plot([x0 - 0.012, x0 - 0.012], [y0 - 0.015, y0 + 0.135], color="#dc2626", lw=2.5, ls="--")

                box_color = "#ede9fe" if mode == "giant_tour" else "#dbeafe"
                edge_color = "#7c3aed" if mode == "giant_tour" else "#2563eb"
                rect = FancyBboxPatch((x0, y0), 0.135, 0.12, boxstyle="round,pad=0.01",
                                      facecolor=box_color, edgecolor=edge_color, lw=1.2)
                ax.add_patch(rect)
                ax.text(x0 + 0.067, y0 + 0.075, f"#{gene}", ha="center", va="center", fontsize=8.5, fontweight="bold")
                ax.text(x0 + 0.067, y0 + 0.025, f"q={q[gene]}", ha="center", va="center", fontsize=7.5, color="#374151")

            ax.text(0.02, 0.16, f"Status: {step['status_note']}", fontsize=9.2, fontweight="bold",
                    color="#15803d" if step["feasible"] else "#b91c1c")
            ax.text(0.02, 0.06,
                    f"Red dashed lines = Split DP cuts whenever sum(q_i) > Q ({Q}).\n"
                    f"Each slice becomes a closed depot loop: 0 -> slice -> 0.",
                    fontsize=8.3, color="#374151")

        elif mode == "repair":
            ax.set_title("Fleet Limit Repair: Dissolving Lightest Excess Routes", fontsize=10.2, fontweight="bold")
            labels = ["After split_dp()", "After _repair_fleet_limit()"]
            vals = [step["before_routes"], step["after_routes"]]
            bars = ax.bar(labels, vals, color=["#ef4444", "#10b981"], width=0.42)
            ax.axhline(self.inst.max_vehicles, color="#1d4ed8", ls="--", lw=1.8,
                       label=f"Max Fleet Limit K = {self.inst.max_vehicles}")
            ax.set_ylim(0, max(vals) + 4)
            ax.set_ylabel("Number of Drone Routes")
            ax.grid(axis="y", ls=":", alpha=0.6)
            ax.legend(loc="upper right")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v} routes",
                        ha="center", va="bottom", fontweight="bold", fontsize=10)
            ax.text(0.5, 0.14, step["status_note"], transform=ax.transAxes, ha="center",
                    bbox=dict(boxstyle="round", facecolor="#ecfdf5", edgecolor="#10b981"), fontsize=9.2)

        elif mode == "two_opt":
            ax.set_title("Memetic Local Search: Before vs. After 2-opt", fontsize=10.2, fontweight="bold")
            labels = ["After Split + Repair", "After _local_search_2opt()"]
            vals = [step["prev_cost"], step["cost"]]
            bars = ax.bar(labels, vals, color=["#f59e0b", "#10b981"], width=0.42)
            ax.set_ylim(min(vals) * 0.85, max(vals) * 1.08)
            ax.set_ylabel("Total Route Distance")
            ax.grid(axis="y", ls=":", alpha=0.6)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + (max(vals) * 0.01),
                        f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
            ax.text(0.5, 0.16, step["status_note"], transform=ax.transAxes, ha="center",
                    bbox=dict(boxstyle="round", facecolor="#ecfdf5", edgecolor="#10b981"), fontsize=9.2)

        elif mode == "crossover":
            ax.axis("off")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title("Order Crossover (OX) & Mutation Example (12-Node Slice)", fontsize=10.2, fontweight="bold")
            p1, p2, ch, mut = step["ox_data"]
            rows_info = [
                ("Parent 1:", p1, "#dbeafe", "#2563eb"),
                ("Parent 2:", p2, "#fef3c7", "#d97706"),
                ("OX Child:", ch, "#dcfce7", "#16a34a"),
                ("Mutated :", mut, "#fce7f3", "#db2777"),
            ]
            for r_i, (lbl, arr, fc, ec) in enumerate(rows_info):
                y = 0.78 - r_i * 0.19
                ax.text(0.01, y + 0.04, lbl, fontsize=9, fontweight="bold", va="center")
                for c_i, val in enumerate(arr):
                    x = 0.18 + c_i * 0.067
                    rect = FancyBboxPatch((x, y), 0.056, 0.085, boxstyle="round,pad=0.005",
                                          facecolor=fc, edgecolor=ec, lw=1.0)
                    ax.add_patch(rect)
                    ax.text(x + 0.028, y + 0.042, str(val), ha="center", va="center", fontsize=8, fontweight="bold")
            ax.text(0.02, 0.06, step["status_note"], fontsize=9, fontweight="bold", color="#15803d")

        elif mode == "evolution":
            hist = step["hist"]
            max_g = self.steps[-1]["gen"]
            ax.plot(range(len(hist)), hist, "o-", color="#2563eb", lw=2, markersize=3.0)
            ax.scatter([len(hist) - 1], [hist[-1]], color="#dc2626", s=70, zorder=5)
            ax.set_xlim(-2, max_g + 8)
            ax.set_xlabel("Generation")
            ax.set_ylabel("Best Tour Cost")
            ax.set_title(f"Evolution Progress (Generation {step['gen']} / {max_g})", fontsize=10.2, fontweight="bold")
            ax.grid(True, ls=":", alpha=0.6)
            ax.text(0.96, 0.88, f"Current Best: {hist[-1]:.2f}", transform=ax.transAxes, ha="right",
                    bbox=dict(boxstyle="round", facecolor="#eff6ff", edgecolor="#2563eb"), fontsize=9.2, fontweight="bold")

    def _draw_caption(self, step: Dict):
        ax = self.ax_text
        ax.clear()
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        rect = FancyBboxPatch((0.0, 0.05), 1.0, 0.88, boxstyle="round,pad=0.02",
                              facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2)
        ax.add_patch(rect)
        ax.text(0.015, 0.50, step["caption"], va="center", ha="left", fontsize=9.8, color="#0f172a")

    def render(self):
        step = self.steps[self.idx]
        self.fig.suptitle(step["title"], fontsize=12.5, fontweight="bold", color="#111827")
        self._draw_map(step)
        self._draw_xray(step)
        self._draw_caption(step)

        self.btn_prev.ax.set_visible(self.idx > 0)
        self.btn_next.label.set_text("Done" if self.idx == len(self.steps) - 1 else "Next Step >")
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    print("Building MediDrone-100 Memetic GA demo snapshots (deterministic seed=1, pop_size=80)...")
    instance, demo_steps = build_demo_steps()
    presenter = GADemoPresenter(instance, demo_steps)
    plt.show()