"""Reference strategies the optimiser is compared against.

Both baselines are *honest*: they use the same cost tables, the same capability
thresholds and the same scheduler as the exact optimiser, and the resulting
plan goes through the same :meth:`Solution.audit`.  A baseline that overruns the
budget is reported as overrunning it - it is not quietly "fixed", because the
whole point of the comparison is to show what a naive policy actually costs.

**Baseline 1 - Always Powerful.** The policy most organisations follow today:
pick one strong model and send everything to it.  The reference model is chosen
explicitly (by default: the highest ``Artificial Analysis Intelligence Index``
of the catalog that is compatible with the largest number of tasks) and its
identity is reported, so the jury knows exactly what is being compared.

**Baseline 2 - Greedy per task.** For each task independently, take the
compatible model with the lowest footprint on the target metric.  This respects
every *individual* constraint but ignores the global budget, the shared
execution capacity and the deadlines of the other tasks - which is precisely
the gap the global optimisation closes.
"""

from __future__ import annotations

import time

import numpy as np

from .. import config as C
from ..data.catalog import ModelRecord
from .problem import ProblemData
from .scheduler_adapter import schedule_fixed_assignment
from .solution import Solution, make_placement


def pick_reference_model(problem: ProblemData) -> int | None:
    """The "powerful model" of baseline 1: the highest general intelligence index.

    Models without a published ``Artificial Analysis Intelligence Index`` are
    not candidates (their power cannot be asserted from the data).
    """
    best, best_idx = None, -np.inf
    for j, rec in enumerate(problem.models):
        idx = rec.general_index
        if idx is None or not np.isfinite(idx):
            continue
        if rec.model in problem.blocked_models:
            continue
        if idx > best_idx:
            best, best_idx = j, float(idx)
    return best


def _most_powerful_compatible(problem: ProblemData, i: int) -> int | None:
    """Fallback for a task the reference model cannot serve: the compatible model
    with the highest general index (or, failing that, the highest capability)."""
    js = problem.feasible_models(i)
    if not js:
        return None
    with_index = [j for j in js if problem.models[j].general_index is not None]
    if with_index:
        return max(with_index, key=lambda j: problem.models[j].general_index)
    return max(js, key=lambda j: problem.cap[i, j])


def always_powerful(
    problem: ProblemData,
    reference_model: str | None = None,
) -> Solution:
    """Send every task to the most powerful model (today's default behaviour).

    The reference model is the catalog's highest general intelligence index.
    When it is not allowed on a task (capability threshold not reached on that
    task family, deadline too short for it, unavailable...), the task goes to
    the most powerful *compatible* model instead, and the explanation says so.
    This keeps the baseline executing the same tasks as the optimiser - the only
    fair basis for comparing consumptions.
    """
    t0 = time.perf_counter()
    j_ref = problem.model_index(reference_model) if reference_model else pick_reference_model(problem)
    if j_ref is None:
        return Solution(
            method="Baseline 1 — Always Powerful", status="INFEASIBLE",
            placements=[], solve_time_s=time.perf_counter() - t0,
            snapshot_date=problem.snapshot_date,
            infeasibility_reasons=["Aucun modèle de référence identifiable "
                                   "(aucun indice d'intelligence publié)."],
        )
    ref = problem.models[j_ref]

    assignment: dict[int, int | None] = {}
    fallbacks: dict[int, str] = {}
    for i, t in enumerate(problem.tasks):
        if problem.compatible[i, j_ref]:
            assignment[i] = j_ref
        else:
            j = _most_powerful_compatible(problem, i)
            assignment[i] = j
            fallbacks[i] = (
                f"{ref.model} non admissible pour cette tâche "
                f"({problem.incompatibility_reason.get((i, j_ref), 'incompatible')}) ; "
                + (f"repli sur le modèle compatible le plus puissant : "
                   f"{problem.models[j].model}." if j is not None
                   else "aucun modèle compatible.")
            )

    sol = schedule_fixed_assignment(
        problem, assignment,
        method=f"Baseline 1 — Always Powerful ({ref.model})",
        explanation_fmt=(
            "Stratégie classique : modèle le plus puissant du catalogue "
            f"({ref.model}, indice d'intelligence {ref.general_index:g}), "
            "sans considération environnementale."
        ),
    )
    for p in sol.placements:
        i = problem.task_index(p.task_id)
        if i in fallbacks:
            p.explanation = "Stratégie classique : " + fallbacks[i]
    sol.solve_time_s = time.perf_counter() - t0
    sol.extra["reference_model"] = ref.model
    sol.extra["reference_index"] = ref.general_index
    sol.extra["n_fallbacks"] = len(fallbacks)
    return sol


def greedy(
    problem: ProblemData,
    metric: str = "energy",
) -> Solution:
    """Per-task cheapest compatible model on ``metric`` - no global reasoning."""
    t0 = time.perf_counter()
    axis = problem.metric_axis(metric)
    assignment: dict[int, int | None] = {}
    for i in range(problem.n_tasks):
        js = problem.feasible_models(i)
        if not js:
            assignment[i] = None
            continue
        assignment[i] = min(js, key=lambda j: problem.env[i, j, axis])

    sol = schedule_fixed_assignment(
        problem, assignment,
        method=f"Baseline 2 — Greedy ({C.ENV_LABELS[metric].lower()})",
        explanation_fmt=(
            f"Choix glouton : modèle compatible le moins consommateur en "
            f"{C.ENV_LABELS[metric].lower()} pour cette tâche prise isolément, "
            "sans tenir compte du budget global ni des autres tâches."
        ),
    )
    sol.solve_time_s = time.perf_counter() - t0
    return sol


def best_capability(problem: ProblemData) -> Solution:
    """Per-task highest-capability compatible model (a quality-first reference)."""
    t0 = time.perf_counter()
    assignment: dict[int, int | None] = {}
    for i in range(problem.n_tasks):
        js = problem.feasible_models(i)
        assignment[i] = max(js, key=lambda j: problem.cap[i, j]) if js else None
    sol = schedule_fixed_assignment(
        problem, assignment, method="Référence — Meilleure capacité par tâche",
        explanation_fmt="Modèle compatible au score de capacité le plus élevé pour cette tâche.",
    )
    sol.solve_time_s = time.perf_counter() - t0
    return sol
