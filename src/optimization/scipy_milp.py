r"""Second exact backend: the pure assignment relaxation solved by ``scipy.optimize.milp``.

CP-SAT solves assignment **and** scheduling together.  This module solves the
assignment part only, as a textbook MILP handed to HiGHS through SciPy:

.. math::

   \min_{x,\,z}\;\; & \sum_{(i,j)\in K} c_{ij}\,x_{ij} \\
   \text{s.t.}\;\; & \sum_{j} x_{ij} = z_i & \forall i \\
                   & z_i = 1 & \forall i \text{ mandatory} \\
                   & \sum_{(i,j)} e^m_{ij} x_{ij} \le B_m - \hat{B}_m & \forall m \\
                   & x_{ij}, z_i \in \{0,1\}

It exists for two reasons.  First, it is an independent implementation of the
same assignment problem in a different solver, so a disagreement with CP-SAT on
an instance without scheduling pressure is a bug signal.  Second, it shows that
the formulation is a genuine MILP and not something only a CP solver can
express.

Because it ignores the timeline, its solutions are scheduled afterwards with the
list rule; a deadline that only a cleverer schedule could meet will therefore be
reported as missed.  That is why CP-SAT, not this module, is the production
engine.
"""

from __future__ import annotations

import time

import numpy as np

from .. import config as C
from ..scheduling.list_scheduler import schedule_fixed_assignment
from .highs_utils import robust_milp
from .problem import ObjectiveSpec, ProblemData
from .solution import Solution, explain_choice

_MIN_CRIT = {"min_energy": "energy", "min_carbon": "carbon", "min_water": "water"}


def solve(
    problem: ProblemData,
    objective: ObjectiveSpec | None = None,
    maximize_executed_first: bool = True,
    time_limit_s: float = 30.0,
) -> Solution:
    """Solve the assignment relaxation with HiGHS via :func:`scipy.optimize.milp`."""
    objective = objective or ObjectiveSpec()
    if objective.mode != "single" or objective.primary not in (
            *_MIN_CRIT, "max_capability", "max_executed"):
        raise NotImplementedError(
            "Le backend SciPy couvre les objectifs mono-critère "
            f"{sorted(set(_MIN_CRIT) | {'max_capability', 'max_executed'})}."
        )

    t0 = time.perf_counter()
    pairs = [(i, j) for i in range(problem.n_tasks) for j in problem.feasible_models(i)]
    if not pairs:
        return Solution(
            method="MILP (SciPy/HiGHS, affectation seule)", status="INFEASIBLE",
            placements=[], solve_time_s=time.perf_counter() - t0,
            snapshot_date=problem.snapshot_date,
            infeasibility_reasons=problem.diagnose(),
        )
    pair_index = {p: k for k, p in enumerate(pairs)}
    n_x = len(pairs)
    n_z = problem.n_tasks
    n_var = n_x + n_z

    # ---- objective --------------------------------------------------------
    c = np.zeros(n_var)
    if objective.primary in _MIN_CRIT:
        axis = problem.metric_axis(_MIN_CRIT[objective.primary])
        for k, (i, j) in enumerate(pairs):
            c[k] = problem.env[i, j, axis]
    elif objective.primary == "max_capability":
        for k, (i, j) in enumerate(pairs):
            c[k] = -problem.cap[i, j] * problem.tasks[i].weight
    else:  # max_executed
        for i in range(problem.n_tasks):
            c[n_x + i] = -problem.tasks[i].weight
    # Deferral must cost something, otherwise "minimise energy" defers all.
    if objective.primary in _MIN_CRIT:
        for i in range(problem.n_tasks):
            c[n_x + i] = -1e-6 * problem.tasks[i].weight

    rows = []
    lb = []
    ub = []

    # sum_j x_ij - z_i = 0
    for i in range(problem.n_tasks):
        row = np.zeros(n_var)
        for j in problem.feasible_models(i):
            row[pair_index[(i, j)]] = 1.0
        row[n_x + i] = -1.0
        rows.append(row)
        lb.append(0.0)
        ub.append(0.0)

    # mandatory tasks
    for i, t in enumerate(problem.tasks):
        if not t.deferrable:
            row = np.zeros(n_var)
            row[n_x + i] = 1.0
            rows.append(row)
            lb.append(1.0)
            ub.append(1.0)

    # dependencies: z_i <= z_k
    by_id = {t.task_id: k for k, t in enumerate(problem.tasks)}
    for i, t in enumerate(problem.tasks):
        for dep in t.depends_on:
            k = by_id.get(dep)
            if k is None:
                continue
            row = np.zeros(n_var)
            row[n_x + i] = 1.0
            row[n_x + k] = -1.0
            rows.append(row)
            lb.append(-np.inf)
            ub.append(0.0)

    # budgets
    for metric in problem.budgets.active_metrics():
        axis = problem.metric_axis(metric)
        row = np.zeros(n_var)
        for k, (i, j) in enumerate(pairs):
            row[k] = problem.env[i, j, axis]
        rows.append(row)
        lb.append(-np.inf)
        ub.append(float(problem.budgets.remaining(metric)))

    # optional first lexicographic stage on the number of executed tasks
    if maximize_executed_first and objective.primary != "max_executed":
        c0 = np.zeros(n_var)
        for i in range(problem.n_tasks):
            c0[n_x + i] = -problem.tasks[i].weight
        A0 = np.array(rows)
        res0 = robust_milp(c0, A0, lb, ub, np.ones(n_var), np.zeros(n_var),
                           np.ones(n_var), time_limit_s)
        if res0.ok:
            best_exec = -res0.fun
            row = np.zeros(n_var)
            for i in range(problem.n_tasks):
                row[n_x + i] = problem.tasks[i].weight
            rows.append(row)
            lb.append(float(best_exec - 1e-6))
            ub.append(np.inf)

    A = np.array(rows)
    res = robust_milp(c, A, lb, ub, np.ones(n_var), np.zeros(n_var),
                      np.ones(n_var), time_limit_s)
    elapsed = time.perf_counter() - t0

    if not res.ok:
        return Solution(
            method="MILP (SciPy/HiGHS, affectation seule)", status="INFEASIBLE",
            placements=[], solve_time_s=elapsed, snapshot_date=problem.snapshot_date,
            infeasibility_reasons=problem.diagnose() or [res.message],
        )

    x = res.x
    assignment: dict[int, int | None] = {i: None for i in range(problem.n_tasks)}
    for k, (i, j) in enumerate(pairs):
        if x[k] > 0.5:
            assignment[i] = j

    sol = schedule_fixed_assignment(
        problem, assignment, method="MILP (SciPy/HiGHS, affectation seule)")
    for p in sol.placements:
        if not p.deferred:
            i = problem.task_index(p.task_id)
            j = problem.model_index(p.model)
            p.explanation = explain_choice(problem, i, j)
    sol.status = "OPTIMAL"
    sol.solve_time_s = elapsed
    sol.objective_value = float(res.fun)
    sol.extra["note"] = (
        "Backend de vérification : l'ordonnancement n'est pas optimisé, il est "
        "reconstruit après coup par la règle de liste."
    )
    return sol
