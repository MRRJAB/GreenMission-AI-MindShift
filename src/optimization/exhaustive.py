"""Exhaustive search - the ground truth used to verify the MILP on small instances.

For an instance with :math:`n` tasks and :math:`m_i` compatible models per task,
there are :math:`\\prod_i (m_i + [\\text{deferrable}_i])` candidate assignments.
This module enumerates them all, schedules each one with the same list rule the
baselines use, keeps those that satisfy every constraint, and returns the best.

It is deliberately slow and deliberately dumb: its value is that it shares no
code with CP-SAT beyond the cost tables, so an agreement between the two is real
evidence that the MILP model is correctly formulated.  The comparison is run by
``tests/test_optimizer_exact.py`` and by ``experiments/exp03_exactness.py``.

The enumeration refuses to start above ``max_combinations`` candidates
(default 2 000 000) instead of hanging.

One caveat, stated plainly: the exhaustive search scores each assignment with
the *list-scheduling* timeline, while CP-SAT searches over schedules too.  The
two therefore agree on the optimal assignment and on the environmental optimum,
but CP-SAT can find a strictly shorter makespan for the same assignment.  The
makespan comparison is reported as "CP-SAT <= exhaustive", not as equality.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from .. import config as C
from ..scheduling.list_scheduler import schedule_fixed_assignment
from .problem import ObjectiveSpec, ProblemData
from .solution import Solution

_CRIT = {
    "min_energy": ("min", lambda s: s.total_energy_wh),
    "min_carbon": ("min", lambda s: s.total_carbon_g),
    "min_water": ("min", lambda s: s.total_water_ml),
    "min_makespan": ("min", lambda s: s.makespan_s),
    "max_capability": ("max", lambda s: s.weighted_mean_capability),
    "max_executed": ("max", lambda s: s.weighted_executed),
}


def count_combinations(problem: ProblemData) -> int:
    total = 1
    for i, t in enumerate(problem.tasks):
        options = len(problem.feasible_models(i)) + (1 if t.deferrable else 0)
        total *= max(options, 1)
        if total > 10 ** 12:
            return total
    return total


def solve(
    problem: ProblemData,
    objective: ObjectiveSpec | None = None,
    max_combinations: int = 2_000_000,
    maximize_executed_first: bool = True,
) -> Solution:
    """Enumerate every assignment and return the best feasible one."""
    objective = objective or ObjectiveSpec()
    if objective.mode != "single":
        raise NotImplementedError(
            "La recherche exhaustive ne gère que le mode 'single' "
            "(un seul critère) ; elle sert de vérification, pas de moteur."
        )
    total = count_combinations(problem)
    if total > max_combinations:
        raise ValueError(
            f"Instance trop grande pour la recherche exhaustive : "
            f"{total:.3g} combinaisons > {max_combinations}. "
            "Réduisez le nombre de tâches ou de modèles."
        )

    t0 = time.perf_counter()
    sense, extract = _CRIT[objective.primary]
    options: list[list[int | None]] = []
    for i, t in enumerate(problem.tasks):
        opt: list[int | None] = list(problem.feasible_models(i))
        if t.deferrable:
            opt.append(None)
        options.append(opt or [None])

    best: Solution | None = None
    best_key = None
    n_feasible = 0
    n_tested = 0

    for combo in itertools.product(*options):
        n_tested += 1
        assignment = {i: j for i, j in enumerate(combo)}
        # cheap pre-checks before paying for the scheduler
        skip = False
        for i, t in enumerate(problem.tasks):
            if assignment[i] is None and not t.deferrable:
                skip = True
                break
        if skip:
            continue
        for metric in problem.budgets.active_metrics():
            axis = problem.metric_axis(metric)
            used = sum(problem.env[i, j, axis] for i, j in assignment.items() if j is not None)
            rem = problem.budgets.remaining(metric)
            if rem is not None and used > rem + 1e-9:
                skip = True
                break
        if skip:
            continue

        sol = schedule_fixed_assignment(problem, assignment,
                                        method="Recherche exhaustive")
        report = sol.audit(problem)
        if not report.satisfied:
            continue
        n_feasible += 1
        value = extract(sol)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        key = (sol.weighted_executed if maximize_executed_first else 0,
               -value if sense == "min" else value)
        if best_key is None or key > best_key:
            best_key, best = key, sol

    elapsed = time.perf_counter() - t0
    if best is None:
        return Solution(
            method="Recherche exhaustive", status="INFEASIBLE", placements=[],
            solve_time_s=elapsed, snapshot_date=problem.snapshot_date,
            infeasibility_reasons=problem.diagnose() or [
                "Aucune des combinaisons énumérées ne satisfait les contraintes."],
            extra={"combinations_total": total, "combinations_tested": n_tested},
        )
    best.method = "Recherche exhaustive (vérification)"
    best.status = "OPTIMAL"
    best.solve_time_s = elapsed
    best.objective_value = extract(best)
    best.extra.update({
        "combinations_total": total,
        "combinations_tested": n_tested,
        "combinations_feasible": n_feasible,
        "objective_primary": objective.primary,
    })
    return best
