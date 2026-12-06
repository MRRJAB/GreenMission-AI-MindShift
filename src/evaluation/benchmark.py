"""Scientific evaluation: the five approaches of the brief, on identical ground.

Rules applied by every function here:

* all strategies run on the **same** tasks, catalog snapshot, estimator and
  constraints;
* every plan is re-audited by :meth:`Solution.audit`; a strategy that violates a
  constraint is reported as such in the ``Contraintes respectées`` column and in
  ``Violations`` - it is never silently repaired;
* reductions are computed against Baseline 1 **only when both plans execute the
  same set of tasks**; otherwise the reduction cell says why it is not comparable
  (a plan that does less work is not "greener", it is smaller);
* the quality column is the *benchmark-based capability proxy*, never a measured
  answer quality (see docs/LIMITATIONS.md).
"""

from __future__ import annotations

import copy
import dataclasses
import random
import time

import numpy as np
import pandas as pd

from .. import config as C
from ..data.catalog import ModelRecord
from ..mathematical_models import environment as env_mod
from ..mathematical_models.uncertainty import NOMINAL, UncertaintyPolicy, robust
from ..optimization import baselines, engine, exhaustive, milp
from ..optimization.problem import (Budgets, ObjectiveSpec, ProblemData, Task,
                                    build_problem)
from ..optimization.solution import Solution


# --------------------------------------------------------------------------- #
# Re-pricing a plan under another policy
# --------------------------------------------------------------------------- #

def reprice(solution: Solution, problem_other: ProblemData) -> dict[str, float]:
    """Footprint of ``solution``'s assignment under ``problem_other``'s cost table.

    Used to answer "what would the nominal plan cost if the prudent (µ+kσ)
    figures materialised?" and vice-versa, without re-solving anything.
    """
    out = {m: 0.0 for m in C.ENV_METRICS}
    for p in solution.executed:
        i = problem_other.task_index(p.task_id)
        j = problem_other.model_index(p.model)
        for m in C.ENV_METRICS:
            out[m] += float(problem_other.env[i, j, problem_other.metric_axis(m)])
    return out


def _row(name: str, sol: Solution, problem: ProblemData, ref: Solution | None,
         extra: dict | None = None) -> dict:
    rep = sol.audit(problem) if sol.placements else None
    ok = bool(rep and rep.satisfied and sol.feasible)
    same_tasks = (ref is not None and sol.placements and ref.placements and
                  {p.task_id for p in sol.executed} == {p.task_id for p in ref.executed})
    def red(metric: str):
        if ref is None or not ref.placements or not sol.placements:
            return None
        if not same_tasks:
            return "non comparable (tâches exécutées différentes)"
        base = ref.total(metric)
        return round((base - sol.total(metric)) / base * 100.0, 2) if base else None

    n_deadline_ok = sum(1 for p in sol.executed
                        if p.deadline_s is None or (p.end_s or 0) <= p.deadline_s + 1e-6)
    row = {
        "Approche": name,
        "Méthode": sol.method,
        "Statut": sol.status,
        "Énergie (Wh)": round(sol.total_energy_wh, 4),
        "Carbone (gCO2e)": round(sol.total_carbon_g, 4),
        "Eau (mL)": round(sol.total_water_ml, 3),
        "Réduction énergie vs B1 (%)": red("energy"),
        "Réduction carbone vs B1 (%)": red("carbon"),
        "Réduction eau vs B1 (%)": red("water"),
        "Capacité moyenne (proxy)": None if np.isnan(sol.mean_capability) else round(sol.mean_capability, 2),
        "Capacité pondérée (proxy)": None if np.isnan(sol.weighted_mean_capability) else round(sol.weighted_mean_capability, 2),
        "Makespan (s)": round(sol.makespan_s, 1),
        "Tâches exécutées": sol.n_executed,
        "Tâches reportées": sol.n_deferred,
        "Délais respectés": f"{n_deadline_ok}/{sol.n_executed}",
        "Contraintes respectées": "oui" if ok else "NON",
        "Taux de contraintes respectées (%)": round(
            100.0 * sum(d["respectée"] for d in rep.details) / len(rep.details), 1) if rep else 0.0,
        "Violations": "; ".join(d["contrainte"] for d in rep.violations()) if rep else
                      "; ".join(sol.infeasibility_reasons[:2]),
        "Temps de calcul (s)": round(sol.solve_time_s, 4),
        "Modèles utilisés": len(sol.models_used),
    }
    if extra:
        row.update(extra)
    return row


# --------------------------------------------------------------------------- #
# The five approaches
# --------------------------------------------------------------------------- #

def compare_approaches(
    tasks: list[Task],
    catalog: list[ModelRecord],
    budgets: Budgets,
    concurrency: int = C.DEFAULT_CONCURRENCY,
    objective: ObjectiveSpec | None = None,
    robust_k: float = C.DEFAULT_ROBUST_K,
    estimation_method: str = "physical",
    time_limit_s: float = 30.0,
    dynamic_events: list[dict] | None = None,
) -> dict:
    """Run Baselines 1-2 and Approaches 3-5 on identical inputs."""
    objective = objective or ObjectiveSpec(mode="single", primary="min_energy")
    p_nom = build_problem(tasks, catalog, budgets=budgets, policy=NOMINAL,
                          estimation_method=estimation_method, concurrency=concurrency)
    p_rob = build_problem(tasks, catalog, budgets=budgets, policy=robust(robust_k),
                          estimation_method=estimation_method, concurrency=concurrency)

    b1 = baselines.always_powerful(p_nom)
    b2 = baselines.greedy(p_nom, metric="energy")
    a3 = milp.solve(p_nom, objective, time_limit_s=time_limit_s)
    a4 = milp.solve(p_rob, objective, time_limit_s=time_limit_s)

    rows = [
        _row("Baseline 1 — Always Powerful", b1, p_nom, b1,
             {"Modèle de référence": b1.extra.get("reference_model")}),
        _row("Baseline 2 — Greedy", b2, p_nom, b1),
        _row("Approche 3 — Optimisation globale", a3, p_nom, b1),
    ]
    # Robust plan, priced nominally (same yardstick as the others)...
    a4_nominal_view = copy.deepcopy(a4)
    if a4.feasible:
        a4_nominal_view = _reprice_solution(a4, p_nom)
    rows.append(_row(f"Approche 4 — Optimisation robuste (k = {robust_k:g})",
                     a4_nominal_view, p_nom, b1,
                     {"Note": "plan choisi avec µ + kσ, chiffré ici en valeurs nominales"}))

    robust_table = []
    if a3.feasible and a4.feasible:
        nominal_plan_robust_cost = reprice(a3, p_rob)
        robust_plan_robust_cost = reprice(a4, p_rob)
        robust_plan_nominal_cost = reprice(a4, p_nom)
        for m in C.ENV_METRICS:
            lim = budgets.limit(m)
            robust_table.append({
                "Indicateur": f"{C.ENV_LABELS[m]} ({C.ENV_UNITS[m]})",
                "Plan nominal — valeurs nominales": round(a3.total(m), 4),
                "Plan nominal — valeurs prudentes (µ+kσ)": round(nominal_plan_robust_cost[m], 4),
                "Plan robuste — valeurs nominales": round(robust_plan_nominal_cost[m], 4),
                "Plan robuste — valeurs prudentes (µ+kσ)": round(robust_plan_robust_cost[m], 4),
                "Budget": lim,
                "Plan nominal tient le budget en prudent ?":
                    None if lim is None else ("oui" if nominal_plan_robust_cost[m] <= lim + 1e-9 else "NON"),
                "Plan robuste tient le budget en prudent ?":
                    None if lim is None else ("oui" if robust_plan_robust_cost[m] <= lim + 1e-9 else "NON"),
            })

    dynamic_rows: list[dict] = []
    if dynamic_events:
        from ..simulation.dynamic import DynamicSimulator
        sim = DynamicSimulator(tasks, catalog, budgets, objective=objective,
                               concurrency=concurrency, time_limit_s=time_limit_s,
                               estimation_method=estimation_method)
        sim.start()
        for ev in dynamic_events:
            _apply_event(sim, ev)
        dynamic_rows = [e.summary() for e in sim.history]
        final = sim.plan
        a5_problem = sim._last_problem
        audit = sim.audit()
        rows.append({
            "Approche": "Approche 5 — Optimisation dynamique",
            "Méthode": final.method,
            "Statut": final.status,
            "Énergie (Wh)": round(final.total_energy_wh, 4),
            "Carbone (gCO2e)": round(final.total_carbon_g, 4),
            "Eau (mL)": round(final.total_water_ml, 3),
            "Réduction énergie vs B1 (%)": "non comparable (charge de travail modifiée par les événements)",
            "Réduction carbone vs B1 (%)": "non comparable",
            "Réduction eau vs B1 (%)": "non comparable",
            "Capacité moyenne (proxy)": None if np.isnan(final.mean_capability) else round(final.mean_capability, 2),
            "Capacité pondérée (proxy)": None if np.isnan(final.weighted_mean_capability) else round(final.weighted_mean_capability, 2),
            "Makespan (s)": round(final.makespan_s, 1),
            "Tâches exécutées": final.n_executed,
            "Tâches reportées": final.n_deferred,
            "Délais respectés": f"{sum(1 for p in final.executed if p.deadline_s is None or (p.end_s or 0) <= p.deadline_s + 1e-6)}/{final.n_executed}",
            "Contraintes respectées": "oui" if audit.satisfied else "NON",
            "Taux de contraintes respectées (%)": round(100.0 * sum(d["respectée"] for d in audit.details) / max(len(audit.details), 1), 1),
            "Violations": "; ".join(d["contrainte"] for d in audit.violations()),
            "Temps de calcul (s)": round(sum(e.plan_after.solve_time_s for e in sim.history), 4),
            "Modèles utilisés": len(final.models_used),
            "Note": f"après {len(sim.history) - 1} événement(s) ; "
                    f"énergie décalée (file d'attente) : {sim.history[-1].shifted['energy']:.3f} Wh",
        })

    return {
        "problem": p_nom,
        "problem_robust": p_rob,
        "solutions": {"B1": b1, "B2": b2, "A3": a3, "A4": a4},
        "table": pd.DataFrame(rows),
        "robust_table": pd.DataFrame(robust_table),
        "dynamic_table": pd.DataFrame(dynamic_rows),
    }


def _reprice_solution(sol: Solution, problem: ProblemData) -> Solution:
    """Copy of ``sol`` whose footprint fields are re-read from ``problem``."""
    out = copy.deepcopy(sol)
    for p in out.executed:
        i = problem.task_index(p.task_id)
        j = problem.model_index(p.model)
        p.energy_wh = float(problem.env[i, j, problem.metric_axis("energy")])
        p.carbon_g = float(problem.env[i, j, problem.metric_axis("carbon")])
        p.water_ml = float(problem.env[i, j, problem.metric_axis("water")])
    return out


def _apply_event(sim, ev: dict):
    kind = ev["kind"]
    if kind == "advance":
        return sim.advance(float(ev["seconds"]))
    if kind == "add_task":
        return sim.add_task(Task(**ev["task"]))
    if kind == "set_budget":
        return sim.set_budget(ev["metric"], ev["value"])
    if kind == "unavailable":
        model = ev.get("model")
        if not model:
            pending = [p for p in sim.plan.executed if sim.state_of(p.task_id) == "pending"]
            if not pending:
                return None
            counts: dict[str, int] = {}
            for p in pending:
                counts[p.model] = counts.get(p.model, 0) + 1
            model = max(counts, key=lambda m: (counts[m], m))
        return sim.set_model_unavailable(model)
    if kind == "complete_next":
        return sim.complete_next()
    if kind == "set_deadline":
        return sim.set_deadline(ev["task_id"], ev["deadline_s"])
    if kind == "set_quality":
        return sim.set_quality(ev["task_id"], ev["min_capability"])
    raise ValueError(f"type d'événement inconnu : {kind!r}")


# --------------------------------------------------------------------------- #
# Synthetic workloads for exactness and scalability (clearly labelled)
# --------------------------------------------------------------------------- #

_TYPES_FOR_SYNTH = ["extraction", "summarization", "translation", "coding", "math",
                    "reasoning", "instruction_following", "writing", "factual_qa"]


def synthetic_workflow(n_tasks: int, seed: int = 0, dependency_prob: float = 0.15,
                       deadline_slack: float = 6.0) -> list[Task]:
    """Random but reproducible workflow - **synthetic**, for benchmarking only.

    Tasks are synthetic; every LLM figure they are priced with comes from the
    official dataset.  Thresholds are drawn low enough that most tasks have
    several compatible models, deadlines are proportional to the workload.
    """
    rng = random.Random(seed)
    tasks: list[Task] = []
    for k in range(n_tasks):
        tt = rng.choice(_TYPES_FOR_SYNTH)
        cap = {"factual_qa": 25, "extraction": 35}.get(tt, 40) + rng.choice([0, 5, 10])
        deps = tuple(t.task_id for t in tasks[-5:] if rng.random() < dependency_prob)
        prio = rng.choice(["low", "normal", "normal", "high", "critical"])
        tasks.append(Task(
            task_id=f"S{k + 1:03d}", name=f"Tâche synthétique {k + 1}",
            task_type=tt, output_tokens=rng.choice([300, 1000, 1500]),
            min_capability=cap,
            priority=prio,
            arrival_s=0.0,
            deadline_s=None if rng.random() < 0.3 else float(60 * deadline_slack + 20 * k),
            # low/normal tasks can wait; high/critical ones are mandatory
            deferrable=prio in ("low", "normal"),
            depends_on=deps,
        ))
    return tasks


def exactness_study(catalog: list[ModelRecord], n_instances: int = 12,
                    n_tasks: int = 4, n_models: int = 6, seed: int = 7,
                    objectives: tuple[str, ...] = ("min_energy", "min_carbon", "min_water", "max_capability"),
                    ) -> pd.DataFrame:
    """MILP vs exhaustive search on small random instances.

    The catalog is subsampled to ``n_models`` models so that exhaustive search
    stays tractable; tasks are synthetic.  Returns one row per (instance,
    objective) with both optima and whether they match.
    """
    rng = random.Random(seed)
    rows = []
    for inst in range(n_instances):
        sub = rng.sample(catalog, k=min(n_models, len(catalog)))
        tasks = synthetic_workflow(n_tasks, seed=seed * 1000 + inst, dependency_prob=0.3)
        # optional budget at 70 % of the greedy energy, to make it bind sometimes
        p0 = build_problem(tasks, sub, concurrency=2)
        g = baselines.greedy(p0)
        budget = Budgets(energy_wh=round(g.total_energy_wh * 0.85, 4)) if inst % 2 else Budgets()
        prob = build_problem(tasks, sub, budgets=budget, concurrency=2)
        if all(not prob.feasible_models(i) for i in range(prob.n_tasks)):
            continue
        for obj in objectives:
            spec = ObjectiveSpec(mode="single", primary=obj)
            t0 = time.perf_counter()
            m = milp.solve(prob, spec, time_limit_s=20)
            t_m = time.perf_counter() - t0
            try:
                e = exhaustive.solve(prob, spec, max_combinations=400_000)
            except ValueError:
                continue
            def val(s: Solution):
                if not s.feasible:
                    return None
                return {"min_energy": s.total_energy_wh, "min_carbon": s.total_carbon_g,
                        "min_water": s.total_water_ml,
                        "max_capability": s.weighted_mean_capability}[obj]
            vm, ve = val(m), val(e)
            match = (vm is None and ve is None) or (
                vm is not None and ve is not None and abs(vm - ve) <= 1e-6 * max(1.0, abs(ve))
                and m.weighted_executed == e.weighted_executed)
            rows.append({
                "Instance": inst, "Objectif": obj, "Budget énergie": budget.energy_wh,
                "Combinaisons énumérées": e.extra.get("combinations_total"),
                "MILP statut": m.status, "Exhaustif statut": e.status,
                "MILP valeur": None if vm is None else round(vm, 6),
                "Exhaustif valeur": None if ve is None else round(ve, 6),
                "MILP tâches exécutées (pondéré)": m.weighted_executed if m.feasible else None,
                "Exhaustif tâches exécutées (pondéré)": e.weighted_executed if e.feasible else None,
                "Identiques": "oui" if match else "NON",
                "MILP temps (s)": round(t_m, 4),
                "Exhaustif temps (s)": round(e.solve_time_s, 4),
            })
    return pd.DataFrame(rows)


def scalability_study(catalog: list[ModelRecord],
                      sizes: tuple[int, ...] = (5, 10, 25, 50, 100),
                      seeds: tuple[int, ...] = (1, 2, 3),
                      time_limit_s: float = 60.0) -> pd.DataFrame:
    """Solve time and quality of each method as the workflow grows (synthetic tasks)."""
    rows = []
    for n in sizes:
        for seed in seeds:
            tasks = synthetic_workflow(n, seed=seed)
            prob0 = build_problem(tasks, catalog, concurrency=4)
            g0 = baselines.greedy(prob0)
            # 90 % of the greedy footprint, but never below what the mandatory
            # tasks need at minimum (+5 %): the study measures scaling, not
            # instances made infeasible by construction.
            ax = prob0.metric_axis("energy")
            floor = sum(min(prob0.env[i, j, ax] for j in prob0.feasible_models(i))
                        for i, t in enumerate(prob0.tasks)
                        if not t.deferrable and prob0.feasible_models(i))
            budget = Budgets(energy_wh=round(max(g0.total_energy_wh * 0.9, floor * 1.05, 1e-3), 4))
            prob = build_problem(tasks, catalog, budgets=budget, concurrency=4)
            runs = [
                ("Baseline 1 — Always Powerful", lambda: baselines.always_powerful(prob)),
                ("Baseline 2 — Greedy", lambda: baselines.greedy(prob)),
                ("MILP + ordonnancement exact", lambda: milp.solve(prob, time_limit_s=time_limit_s, exact_schedule=True)),
                ("MILP + règle de liste", lambda: milp.solve(prob, time_limit_s=time_limit_s, exact_schedule=False)),
            ]
            for name, fn in runs:
                t0 = time.perf_counter()
                s = fn()
                wall = time.perf_counter() - t0
                rep = s.audit(prob) if s.placements else None
                rows.append({
                    "Tâches": n, "Graine": seed, "Méthode": name, "Statut": s.status,
                    "Budget énergie (Wh)": budget.energy_wh,
                    "Temps de calcul (s)": round(wall, 4),
                    "Énergie (Wh)": round(s.total_energy_wh, 4),
                    "Tâches exécutées": s.n_executed, "Tâches reportées": s.n_deferred,
                    "Makespan (s)": round(s.makespan_s, 1),
                    "Contraintes respectées": "oui" if (rep and rep.satisfied) else "NON",
                    "Ordonnancement": (s.extra.get("schedule") or {}).get("source", "règle de liste")
                    if s.extra.get("schedule") else "règle de liste",
                    "Variables binaires (affectation)": int(prob.compatible.sum()) + prob.n_tasks,
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Validation of the environmental estimator
# --------------------------------------------------------------------------- #

def interpolation_study(records: list[ModelRecord]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Masked-midpoint validation of the linear and physical estimators."""
    raw = pd.DataFrame(env_mod.masked_midpoint_validation(records))
    if raw.empty:
        return raw, raw
    summary = []
    for method in ("linear", "physical"):
        for metric in C.ENV_METRICS:
            e = raw[f"{method}_{metric}_rel_err_pct"].dropna()
            summary.append({
                "Estimateur": {"linear": "Interpolation linéaire par morceaux",
                               "physical": "Modèle physique calibré"}[method],
                "Grandeur": C.ENV_LABELS[metric],
                "n": int(len(e)),
                "MAPE (%)": round(float(e.abs().mean()), 2),
                "Erreur absolue médiane (%)": round(float(e.abs().median()), 2),
                "Biais moyen (%)": round(float(e.mean()), 2),
                "P90 |erreur| (%)": round(float(e.abs().quantile(0.9)), 2),
                "Max |erreur| (%)": round(float(e.abs().max()), 2),
            })
    return raw, pd.DataFrame(summary)


def physical_identity_study(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Check the identities linking the dataset's impact and infrastructure columns."""
    d = snapshot.copy()
    e = d[C.COL_ENERGY_MEAN]
    checks = []

    def add(name, ratio, formula):
        r = ratio.replace([np.inf, -np.inf], np.nan).dropna()
        checks.append({
            "Relation vérifiée": name, "Formule": formula, "n": int(len(r)),
            "Ratio médian": round(float(r.median()), 6),
            "Écart relatif max": float((r - 1).abs().max()),
        })

    add("Combined = moyenne de Min et Max (énergie)",
        (d[C.COL_ENERGY_MIN_MEAN] + d[C.COL_ENERGY_MAX_MEAN]) / 2 / e,
        "(Mean Min + Mean Max) / 2 = Mean Combined")
    add("Std Combined = moyenne des Std Min et Max (énergie)",
        (d[C.COL_ENERGY_MIN_STD] + d[C.COL_ENERGY_MAX_STD]) / 2 / d[C.COL_ENERGY_STD],
        "(Std Min + Std Max) / 2 = Std Combined")
    add("Carbone = Énergie × CIF", d[C.COL_CARBON_MEAN] / (e * d[C.COL_CIF]),
        "gCO2e = Wh × kgCO2e/kWh")
    add("Eau source = Énergie × WUE source",
        d[C.COL_WATER_SOURCE_MEAN] / (e * d[C.COL_WUE_SOURCE]), "mL = Wh × L/kWh")
    add("Eau site = Énergie / PUE × WUE site",
        d[C.COL_WATER_SITE_MEAN] / (e / d[C.COL_PUE] * d[C.COL_WUE_SITE]),
        "mL = (Wh / PUE) × L/kWh")
    add("Eau totale = site + source",
        (d[C.COL_WATER_SITE_MEAN] + d[C.COL_WATER_SOURCE_MEAN]) / d[C.COL_WATER_MEAN],
        "site + source = Site & Source")

    # Physical energy model, on the Max scenario
    x = d[C.COL_QUERY_LENGTH].astype(float)
    times = []
    for f, v in zip(C.TTFT_PERCENTILE_COLUMNS, C.TPS_PERCENTILE_COLUMNS):
        times.append(d[f] + x / d[v])
    mean_t = pd.concat(times, axis=1).mean(axis=1)
    p_eff = (d[C.COL_GPU_POWER] * d[C.COL_GPU_UTIL_MAX]
             + d[C.COL_NONGPU_POWER] * d[C.COL_NONGPU_UTIL]) * d[C.COL_PUE]
    pred = p_eff * mean_t / 3600 * 1000
    r = (pred / d[C.COL_ENERGY_MAX_MEAN]).replace([np.inf, -np.inf], np.nan).dropna()
    checks.append({
        "Relation vérifiée": "Énergie Max ≈ P_eff × moyenne des 5 scénarios (TTFT + x / débit)",
        "Formule": "P_eff · mean_i(f_i + x/v_i) · 1000/3600",
        "n": int(len(r)),
        "Ratio médian": round(float(r.median()), 4),
        "Écart relatif max": float((r - 1).abs().max()),
        "P5 ratio": round(float(r.quantile(0.05)), 4),
        "P95 ratio": round(float(r.quantile(0.95)), 4),
    })
    return pd.DataFrame(checks)


apply_event = _apply_event  # public alias used by the UI
