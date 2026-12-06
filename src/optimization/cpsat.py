r"""Exact optimiser: a mixed-integer / constraint-programming model solved by CP-SAT.

Mathematical formulation
------------------------

Sets: tasks :math:`i \in I`, models :math:`j \in J`, and the compatible pairs
:math:`K = \{(i,j) : \mathrm{cap}_{ij} \ge \underline{q}_i,\ \text{ctx}_j \ge
\underline{c}_i,\ j \text{ available},\ a_i + p_{ij} \le d_i\}`.

Decision variables

.. math::

   x_{ij} &\in \{0,1\} && \text{task } i \text{ runs on model } j,\ (i,j)\in K \\
   z_i    &\in \{0,1\} && \text{task } i \text{ is executed (not deferred)} \\
   s_i    &\in \mathbb{Z}_{\ge 0} && \text{start time of task } i \\
   u_i    &\in \mathbb{Z}_{\ge 0} && \text{tardiness of task } i \text{ (soft mode only)}

Constraints

.. math::

   \textstyle\sum_{j:(i,j)\in K} x_{ij} = z_i &\quad \forall i
     &&\text{(single assignment / deferral)} \\
   z_i = 1 &\quad \forall i \text{ mandatory} &&\text{(never deferred silently)} \\
   \textstyle\sum_{(i,j)\in K} e^{m}_{ij} x_{ij} \le B_m - \hat{B}_m &\quad \forall m
     &&\text{(energy / carbon / water budgets)} \\
   s_i \ge a_i,\quad e_i = s_i + \textstyle\sum_j p_{ij}x_{ij} & &&\text{(release, duration)} \\
   e_i \le d_i + u_i &\quad \forall i \text{ with a deadline} &&\text{(deadlines)} \\
   s_i \ge e_{i'} \text{ and } z_i \le z_{i'} &\quad \forall i' \in \mathrm{pred}(i)
     &&\text{(dependencies)} \\
   \textstyle\sum_{i \text{ active at } t} 1 \le W &\quad \forall t
     &&\text{(concurrency, as a cumulative constraint)}

Objectives are never a raw sum of Wh, gCO2e, mL and seconds.  Each criterion is
normalised by its own achievable range on the instance before being combined;
see :func:`_criterion_ranges` and ``docs/METHODOLOGY.md``.

**Deferral is a last resort, not a free way to look green.** Unless the caller
asks otherwise, the model first maximises the priority-weighted number of
executed tasks, fixes that value, and only then optimises the environmental or
quality objective.  Without this stage, "minimise energy" has the degenerate
optimum "defer everything", which would make the comparison with the baselines
meaningless.
"""

from __future__ import annotations

import math
import time

import numpy as np
try:  # pragma: no cover - availability depends on the machine
    from ortools.sat.python import cp_model
    _IMPORT_ERROR: Exception | None = None
except Exception as _exc:  # OSError on machines with an application-control policy
    cp_model = None  # type: ignore[assignment]
    _IMPORT_ERROR = _exc


def is_available() -> bool:
    """Whether CP-SAT can actually be loaded in this interpreter."""
    return cp_model is not None


def unavailable_reason() -> str:
    if _IMPORT_ERROR is None:
        return ""
    return (
        "OR-Tools CP-SAT n'a pas pu être chargé sur cette machine : "
        f"{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}. "
        "Le moteur exact de GreenMission AI fonctionne sans CP-SAT, via "
        "SciPy/HiGHS (voir src/optimization/milp.py)."
    )

from .. import config as C
from .problem import PRIORITY_LEVELS, ObjectiveSpec, ProblemData
from .solution import Solution, explain_choice, make_placement

_SENSE = {
    "min_energy": ("min", "energy"),
    "min_carbon": ("min", "carbon"),
    "min_water": ("min", "water"),
    "min_makespan": ("min", "makespan"),
    "max_capability": ("max", "capability"),
    "max_executed": ("max", "executed"),
}

NORM_SCALE = 1_000_000  # integer resolution of the normalised objective


def _scaled_env(problem: ProblemData, i: int, j: int, metric: str) -> int:
    v = problem.env[i, j, problem.metric_axis(metric)]
    return int(round(v * C.ENV_SCALES[metric]))


def _scaled_time(problem: ProblemData, i: int, j: int) -> int:
    return max(1, int(round(problem.time_s[i, j] * C.TIME_SCALE)))


def _horizon(problem: ProblemData) -> int:
    """A finite, safe upper bound on any completion time, in deciseconds."""
    if problem.horizon_s is not None:
        base = problem.horizon_s * C.TIME_SCALE
    else:
        base = 0.0
        for i in range(problem.n_tasks):
            js = problem.feasible_models(i)
            if js:
                base += max(_scaled_time(problem, i, j) for j in js)
            base += problem.tasks[i].arrival_s * C.TIME_SCALE
    deadlines = [t.deadline_s for t in problem.tasks if t.deadline_s is not None]
    if deadlines:
        base = max(base, max(deadlines) * C.TIME_SCALE)
    return int(max(base, 1)) + 10


def _criterion_ranges(problem: ProblemData) -> dict[str, tuple[int, int]]:
    """Best and worst achievable total for each criterion, in scaled integers.

    The bounds come from assigning each task to its individually best / worst
    compatible model - a valid outer approximation of the achievable range,
    which is all a normalisation needs.
    """
    ranges: dict[str, tuple[int, int]] = {}
    for metric in C.ENV_METRICS:
        lo = hi = 0
        for i in range(problem.n_tasks):
            js = problem.feasible_models(i)
            if not js:
                continue
            vals = [_scaled_env(problem, i, j, metric) for j in js]
            lo += min(vals)
            hi += max(vals)
        ranges[metric] = (lo, max(hi, lo + 1))
    # makespan: at best the longest single task, at worst everything serial
    best = 0
    worst = 0
    for i in range(problem.n_tasks):
        js = problem.feasible_models(i)
        if not js:
            continue
        best = max(best, min(_scaled_time(problem, i, j) for j in js))
        worst += max(_scaled_time(problem, i, j) for j in js)
    ranges["makespan"] = (best, max(worst, best + 1))
    # capability: priority-weighted sum, scaled
    lo = hi = 0
    for i in range(problem.n_tasks):
        js = problem.feasible_models(i)
        if not js:
            continue
        w = problem.tasks[i].weight
        vals = [int(round(problem.cap[i, j] * C.CAPABILITY_SCALE)) * w for j in js]
        lo += min(vals)
        hi += max(vals)
    ranges["capability"] = (lo, max(hi, lo + 1))
    total_w = sum(t.weight for t in problem.tasks)
    ranges["executed"] = (0, max(total_w, 1))
    return ranges


class _Model:
    """The CP-SAT model and its expressions, built once and reused per stage."""

    def __init__(self, problem: ProblemData, allow_tardiness: bool = False):
        self.p = problem
        self.m = cp_model.CpModel()
        self.H = _horizon(problem)
        n, nm = problem.n_tasks, problem.n_models

        self.x: dict[tuple[int, int], cp_model.IntVar] = {}
        self.z: list[cp_model.IntVar] = []
        self.start: list[cp_model.IntVar] = []
        self.end: list[cp_model.IntVar] = []
        self.dur: list[cp_model.IntVar] = []
        self.tard: list[cp_model.IntVar] = []
        intervals = []

        for i, t in enumerate(problem.tasks):
            js = problem.feasible_models(i)
            z = self.m.NewBoolVar(f"z_{i}")
            self.z.append(z)
            for j in js:
                self.x[(i, j)] = self.m.NewBoolVar(f"x_{i}_{j}")
            # single assignment / deferral
            self.m.Add(sum(self.x[(i, j)] for j in js) == z)
            if not t.deferrable:
                self.m.Add(z == 1)        # mandatory tasks are never deferred
            if not js:
                self.m.Add(z == 0)

            a = int(round(t.arrival_s * C.TIME_SCALE))
            s = self.m.NewIntVar(a, self.H, f"s_{i}")
            d = self.m.NewIntVar(0, self.H, f"d_{i}")
            e = self.m.NewIntVar(0, self.H, f"e_{i}")
            self.start.append(s)
            self.dur.append(d)
            self.end.append(e)
            if js:
                self.m.Add(d == sum(_scaled_time(problem, i, j) * self.x[(i, j)] for j in js))
            else:
                self.m.Add(d == 0)
            self.m.Add(e == s + d)

            tard = self.m.NewIntVar(0, self.H if allow_tardiness else 0, f"u_{i}")
            self.tard.append(tard)
            if t.deadline_s is not None:
                dl = int(round(t.deadline_s * C.TIME_SCALE))
                self.m.Add(e <= dl + tard).OnlyEnforceIf(z)

            intervals.append(self.m.NewOptionalIntervalVar(s, d, e, z, f"iv_{i}"))

        # concurrency, as a cumulative resource of capacity W
        self.m.AddCumulative(intervals, [1] * n, problem.concurrency)

        # dependencies
        by_id = {t.task_id: k for k, t in enumerate(problem.tasks)}
        for i, t in enumerate(problem.tasks):
            for dep in t.depends_on:
                if dep not in by_id:
                    raise ValueError(
                        f"Tâche {t.task_id} dépend de {dep!r}, absent du workflow.")
                k = by_id[dep]
                self.m.Add(self.start[i] >= self.end[k]).OnlyEnforceIf(self.z[i])
                self.m.Add(self.z[i] <= self.z[k])

        # budgets
        for metric in problem.budgets.active_metrics():
            rem = problem.budgets.remaining(metric)
            cap_int = int(math.floor(rem * C.ENV_SCALES[metric]))
            self.m.Add(
                sum(_scaled_env(problem, i, j, metric) * var
                    for (i, j), var in self.x.items()) <= cap_int
            )

        # expressions used by the objectives
        self.makespan = self.m.NewIntVar(0, self.H, "makespan")
        for i in range(n):
            self.m.Add(self.makespan >= self.end[i]).OnlyEnforceIf(self.z[i])
        self.m.Add(self.makespan >= 0)

        self.expr = {
            "energy": sum(_scaled_env(problem, i, j, "energy") * v
                          for (i, j), v in self.x.items()),
            "carbon": sum(_scaled_env(problem, i, j, "carbon") * v
                          for (i, j), v in self.x.items()),
            "water": sum(_scaled_env(problem, i, j, "water") * v
                         for (i, j), v in self.x.items()),
            "makespan": self.makespan,
            "capability": sum(int(round(problem.cap[i, j] * C.CAPABILITY_SCALE))
                              * problem.tasks[i].weight * v
                              for (i, j), v in self.x.items()),
            "executed": sum(problem.tasks[i].weight * self.z[i] for i in range(n)),
            "tardiness": sum(self.tard),
            "deferred_weight": sum(problem.tasks[i].weight * (1 - self.z[i])
                                   for i in range(n)),
        }
        self.ranges = _criterion_ranges(problem)


def _weighted_objective(mdl: _Model, spec: ObjectiveSpec):
    """Normalised weighted sum, as an integer linear expression to minimise."""
    terms = []
    for key, w in spec.weights.items():
        sense, crit = _SENSE[key]
        lo, hi = mdl.ranges[crit]
        span = max(hi - lo, 1)
        coef = int(round(w * NORM_SCALE / span))
        if coef == 0:
            coef = 1 if w > 0 else 0
        terms.append(coef * mdl.expr[crit] if sense == "min" else -coef * mdl.expr[crit])
    if spec.deferral_penalty:
        lo, hi = mdl.ranges["executed"]
        coef = int(round(spec.deferral_penalty * NORM_SCALE / max(hi - lo, 1)))
        terms.append(coef * mdl.expr["deferred_weight"])
    if spec.tardiness_penalty:
        coef = int(round(spec.tardiness_penalty * NORM_SCALE / max(mdl.H, 1)))
        terms.append(coef * mdl.expr["tardiness"])
    return sum(terms)


def _extract(problem: ProblemData, mdl: _Model, solver: cp_model.CpSolver,
             method: str, status_name: str, objective_value, elapsed: float) -> Solution:
    placements = []
    starts: list[tuple[float, int, int | None]] = []
    for i in range(problem.n_tasks):
        if solver.Value(mdl.z[i]) == 0:
            placements.append(make_placement(problem, i, None))
            continue
        chosen = None
        for j in problem.feasible_models(i):
            if solver.Value(mdl.x[(i, j)]) == 1:
                chosen = j
                break
        s = solver.Value(mdl.start[i]) / C.TIME_SCALE
        starts.append((s, i, chosen))
    starts.sort()
    for order, (s, i, j) in enumerate(starts, start=1):
        placements.append(make_placement(
            problem, i, j, start_s=s, order=order,
            explanation=explain_choice(problem, i, j),
        ))
    placements.sort(key=lambda p: (p.deferred, p.order if p.order is not None else 1e9))
    return Solution(
        method=method, status=status_name, placements=placements,
        objective_value=objective_value, solve_time_s=elapsed,
        snapshot_date=problem.snapshot_date,
        policy_description=problem.policy.describe(),
    )


def _suggestions(problem: ProblemData) -> list[str]:
    """Constraint relaxations that *could* restore feasibility - never applied."""
    out: list[str] = []
    for metric in problem.budgets.active_metrics():
        axis = problem.metric_axis(metric)
        need = 0.0
        for i, t in enumerate(problem.tasks):
            js = problem.feasible_models(i)
            if js and not t.deferrable:
                need += min(problem.env[i, j, axis] for j in js)
        rem = problem.budgets.remaining(metric) or 0.0
        if need > rem:
            out.append(
                f"Augmenter le budget {C.ENV_LABELS[metric].lower()} à au moins "
                f"{need:.2f} {C.ENV_UNITS[metric]} (il manque "
                f"{need - rem:.2f} {C.ENV_UNITS[metric]} pour les seules tâches "
                "obligatoires)."
            )
    tight = [t for i, t in enumerate(problem.tasks) if not problem.feasible_models(i)]
    for t in tight:
        out.append(
            f"Abaisser le seuil de capacité de « {t.name} » (actuellement "
            f"{t.min_capability:.0f}) ou allonger son délai : aucun modèle du "
            "catalogue ne satisfait ses contraintes."
        )
    mandatory = [t.name for t in problem.tasks if not t.deferrable]
    if mandatory:
        out.append(
            "Rendre reportable une des tâches actuellement obligatoires "
            f"({', '.join(mandatory[:4])}{'…' if len(mandatory) > 4 else ''}) "
            "libérerait du budget."
        )
    out.append(f"Augmenter la concurrence autorisée (actuellement "
               f"{problem.concurrency} tâche(s) en parallèle) raccourcirait le planning.")
    return out


def solve(
    problem: ProblemData,
    objective: ObjectiveSpec | None = None,
    time_limit_s: float = 30.0,
    workers: int = 8,
    maximize_executed_first: bool = True,
    allow_tardiness: bool = False,
    extra_constraints: list[tuple[str, str, float]] | None = None,
) -> Solution:
    """Solve the assignment + scheduling problem exactly (CP-SAT).

    Parameters
    ----------
    objective
        Defaults to ``min_energy`` in single mode.
    maximize_executed_first
        Run a first lexicographic stage maximising the priority-weighted number
        of executed tasks and freeze it.  Keep this on for any comparison
        against the baselines (see the module docstring).
    extra_constraints
        ``(criterion, sense, bound)`` triples used by the epsilon-constraint
        Pareto generator, e.g. ``[("energy", "<=", 12.5)]`` in natural units.
    """
    if not is_available():
        return Solution(
            method="MILP exact (CP-SAT)", status="UNAVAILABLE", placements=[],
            snapshot_date=problem.snapshot_date,
            infeasibility_reasons=[unavailable_reason()],
        )
    objective = objective or ObjectiveSpec()
    t0 = time.perf_counter()

    reasons = problem.diagnose()
    mdl = _Model(problem, allow_tardiness=allow_tardiness)

    if extra_constraints:
        for crit, sense, bound in extra_constraints:
            if crit in C.ENV_METRICS:
                scaled = int(round(bound * C.ENV_SCALES[crit]))
            elif crit == "makespan":
                scaled = int(round(bound * C.TIME_SCALE))
            elif crit == "capability":
                scaled = int(round(bound * C.CAPABILITY_SCALE))
            else:
                scaled = int(round(bound))
            if sense == "<=":
                mdl.m.Add(mdl.expr[crit] <= scaled)
            elif sense == ">=":
                mdl.m.Add(mdl.expr[crit] >= scaled)
            else:
                raise ValueError(f"sens de contrainte invalide : {sense!r}")

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_workers = int(workers)

    stages: list[tuple[str, str]] = []
    if maximize_executed_first:
        stages.append(("max", "executed"))
    if objective.mode == "single":
        stages.append(_SENSE[objective.primary])
    elif objective.mode == "lexicographic":
        stages.extend(_SENSE[k] for k in objective.priority_order)

    log_lines: list[str] = []
    status = None
    obj_value = None

    if objective.mode == "weighted":
        if maximize_executed_first:
            mdl.m.Maximize(mdl.expr["executed"])
            status = solver.Solve(mdl.m)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                best = int(solver.ObjectiveValue())
                mdl.m.Add(mdl.expr["executed"] >= best)
                log_lines.append(f"Étape lexicographique : tâches exécutées (pondéré) = {best}")
        # Minimize() replaces any previously declared objective.
        expr = _weighted_objective(mdl, objective)
        mdl.m.Minimize(expr)
        status = solver.Solve(mdl.m)
        obj_value = solver.ObjectiveValue() / NORM_SCALE if status in (
            cp_model.OPTIMAL, cp_model.FEASIBLE) else None
        log_lines.append("Objectif : somme pondérée d'indicateurs normalisés.")
    else:
        for n_stage, (sense, crit) in enumerate(stages):
            if sense == "max":
                mdl.m.Maximize(mdl.expr[crit])
            else:
                mdl.m.Minimize(mdl.expr[crit])
            status = solver.Solve(mdl.m)
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                break
            best = solver.ObjectiveValue()
            obj_value = best
            last = n_stage == len(stages) - 1
            tol = 0.0 if crit == "executed" else objective.lex_tolerance
            if not last:
                if sense == "max":
                    bound = int(math.floor(best * (1 - tol)))
                    mdl.m.Add(mdl.expr[crit] >= bound)
                else:
                    bound = int(math.ceil(best * (1 + tol)) if best >= 0 else math.ceil(best))
                    mdl.m.Add(mdl.expr[crit] <= bound)
            log_lines.append(
                f"Étape {n_stage + 1} : {sense} {crit} = {best:.0f} (unités entières)"
            )

    elapsed = time.perf_counter() - t0
    status_name = solver.StatusName(status) if status is not None else "MODEL_INVALID"

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sol = Solution(
            method="MILP exact (CP-SAT)", status=status_name, placements=[],
            objective_value=None, solve_time_s=elapsed,
            snapshot_date=problem.snapshot_date,
            policy_description=problem.policy.describe(),
            infeasibility_reasons=reasons or [
                "Aucune affectation ne satisfait simultanément toutes les contraintes "
                "(budget, délais, capacité, dépendances, concurrence)."
            ],
            suggestions=_suggestions(problem),
            solver_log="\n".join(log_lines),
        )
        return sol

    sol = _extract(problem, mdl, solver, "MILP exact (CP-SAT)", status_name,
                   obj_value, elapsed)
    sol.solver_log = "\n".join(log_lines)
    sol.extra["ranges"] = mdl.ranges
    sol.extra["objective_mode"] = objective.mode
    sol.extra["objective_primary"] = objective.primary
    return sol
