r"""The exact optimisation engine: a MILP solved by HiGHS, with a scheduling decomposition.

Master problem - assignment
---------------------------

.. math::

   \min_{x,z}\;\; & \sum_k \lambda_k \tilde c_k(x,z) \\
   \text{s.t.}\;\;
   & \sum_{j:(i,j)\in K} x_{ij} = z_i && \forall i \\
   & z_i = 1 && \forall i \text{ obligatoire} \\
   & z_i \le z_{i'} && \forall i' \in \mathrm{pred}(i) \\
   & \sum_{(i,j)\in K} e^m_{ij} x_{ij} \le B_m - \hat B_m && \forall m \in \{E, C, W\} \\
   & \textstyle\sum_{(i,j)} p_{ij} x_{ij} \le W \cdot \mu,\quad \mu \ge p_{ij} x_{ij}
     && \text{(borne inférieure du makespan)} \\
   & x_{ij}, z_i \in \{0,1\}

:math:`K` is the set of compatible pairs; the minimum-capability, context-window,
availability and "a model fast enough to meet the deadline on its own" conditions
are all enforced by excluding pairs from :math:`K`, which is exact and keeps the
model small.

Sub-problem - scheduling
------------------------

For the assignment the master returns, :mod:`src.scheduling.exact_scheduler`
solves the time-indexed scheduling MILP exactly.  Two outcomes:

* **feasible** - the plan is complete.  If the objective does not involve the
  makespan, the master's optimum *is* the global optimum and the status is
  ``OPTIMAL``.
* **infeasible** - no schedule meets the deadlines with these durations.  A
  no-good cut :math:`\sum_{(i,j)\in A} x_{ij} \le |A| - 1` forbids exactly that
  assignment, and the master is re-solved.  This is logic-based Benders
  decomposition; it is exact as long as the loop runs to completion, and the
  number of iterations actually used is reported in every result.

When the objective involves the makespan, the master only has a *lower bound*
:math:`\mu` on it, so the loop keeps an incumbent and stops as soon as
:math:`\mu^\star \ge M_\text{incumbent}` - at which point optimality is proven.
If the iteration budget runs out first, the status is ``FEASIBLE`` and never
``OPTIMAL``: a bound that was not proven is not claimed.

Normalisation
-------------

Wh, gCO2e, mL, seconds and capability points are never added together.  Each
criterion is divided by its achievable range on the instance
(:func:`criterion_ranges`) before being weighted, so the objective is
dimensionless and the weights mean what they say.

Deferral
--------

``maximize_executed_first=True`` (the default) runs a first lexicographic stage
that maximises the priority-weighted number of executed tasks and freezes it.
Without it, "minimise energy" has the degenerate optimum "defer everything",
and the comparison against the baselines would be meaningless.
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import coo_matrix

from .. import config as C
from ..scheduling.exact_scheduler import compact, schedule_exact
from ..scheduling.list_scheduler import schedule_fixed_assignment
from .highs_utils import robust_milp
from .problem import ObjectiveSpec, ProblemData
from .solution import Solution, explain_choice, make_placement

BACKEND_NAME = "MILP exact (SciPy / HiGHS) + ordonnancement exact"

_CRIT_OF = {
    "min_energy": ("min", "energy"),
    "min_carbon": ("min", "carbon"),
    "min_water": ("min", "water"),
    "min_makespan": ("min", "makespan"),
    "max_capability": ("max", "capability"),
    "max_executed": ("max", "executed"),
}


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #

def criterion_ranges(problem: ProblemData) -> dict[str, tuple[float, float]]:
    """Best / worst achievable total of each criterion, in natural units."""
    out: dict[str, tuple[float, float]] = {}
    for metric in C.ENV_METRICS:
        lo = hi = 0.0
        axis = problem.metric_axis(metric)
        for i in range(problem.n_tasks):
            js = problem.feasible_models(i)
            if not js:
                continue
            vals = [problem.env[i, j, axis] for j in js]
            lo += min(vals)
            hi += max(vals)
        out[metric] = (lo, max(hi, lo + 1e-9))
    best = worst = 0.0
    for i in range(problem.n_tasks):
        js = problem.feasible_models(i)
        if not js:
            continue
        best = max(best, min(problem.time_s[i, j] for j in js))
        worst += max(problem.time_s[i, j] for j in js)
    out["makespan"] = (best, max(worst, best + 1e-9))
    lo = hi = 0.0
    for i in range(problem.n_tasks):
        js = problem.feasible_models(i)
        if not js:
            continue
        w = problem.tasks[i].weight
        vals = [problem.cap[i, j] * w for j in js]
        lo += min(vals)
        hi += max(vals)
    out["capability"] = (lo, max(hi, lo + 1e-9))
    total_w = float(sum(t.weight for t in problem.tasks))
    out["executed"] = (0.0, max(total_w, 1.0))
    return out


# --------------------------------------------------------------------------- #
# Master problem
# --------------------------------------------------------------------------- #

@dataclasses.dataclass
class _Master:
    problem: ProblemData
    pairs: list[tuple[int, int]]
    pair_index: dict[tuple[int, int], int]
    n_x: int
    n_var: int
    i_mu: int
    rows: list[tuple[list[int], list[float], float, float]]
    ranges: dict[str, tuple[float, float]]

    @property
    def i_z0(self) -> int:
        return self.n_x


def _build_master(problem: ProblemData) -> _Master:
    pairs = [(i, j) for i in range(problem.n_tasks) for j in problem.feasible_models(i)]
    pair_index = {p: k for k, p in enumerate(pairs)}
    n_x = len(pairs)
    n_z = problem.n_tasks
    i_mu = n_x + n_z                     # makespan lower bound (continuous)
    n_var = i_mu + 1

    rows: list[tuple[list[int], list[float], float, float]] = []

    # single assignment / deferral:  sum_j x_ij - z_i = 0
    for i in range(problem.n_tasks):
        cols = [pair_index[(i, j)] for j in problem.feasible_models(i)] + [n_x + i]
        vals = [1.0] * (len(cols) - 1) + [-1.0]
        rows.append((cols, vals, 0.0, 0.0))

    # mandatory tasks
    for i, t in enumerate(problem.tasks):
        if not t.deferrable:
            rows.append(([n_x + i], [1.0], 1.0, 1.0))

    # dependencies: z_i - z_k <= 0
    by_id = {t.task_id: k for k, t in enumerate(problem.tasks)}
    for i, t in enumerate(problem.tasks):
        for dep in t.depends_on:
            k = by_id.get(dep)
            if k is None:
                raise ValueError(
                    f"Tâche {t.task_id} dépend de {dep!r}, absent du workflow.")
            rows.append(([n_x + i, n_x + k], [1.0, -1.0], -np.inf, 0.0))

    # budgets
    for metric in problem.budgets.active_metrics():
        axis = problem.metric_axis(metric)
        cols = list(range(n_x))
        vals = [problem.env[i, j, axis] for (i, j) in pairs]
        rows.append((cols, vals, -np.inf, float(problem.budgets.remaining(metric))))

    # makespan lower bound:  mu >= total_busy / W   and   mu >= p_ij x_ij
    cols = [i_mu] + list(range(n_x))
    vals = [float(problem.concurrency)] + [-problem.time_s[i, j] for (i, j) in pairs]
    rows.append((cols, vals, 0.0, np.inf))
    for k, (i, j) in enumerate(pairs):
        rows.append(([i_mu, k], [1.0, -float(problem.time_s[i, j])], 0.0, np.inf))

    return _Master(problem, pairs, pair_index, n_x, n_var, i_mu, rows,
                   criterion_ranges(problem))


def _expr(master: _Master, criterion: str) -> np.ndarray:
    """Linear coefficient vector of a criterion over the master's variables."""
    p = master.problem
    c = np.zeros(master.n_var)
    if criterion in C.ENV_METRICS:
        axis = p.metric_axis(criterion)
        for k, (i, j) in enumerate(master.pairs):
            c[k] = p.env[i, j, axis]
    elif criterion == "makespan":
        c[master.i_mu] = 1.0
    elif criterion == "capability":
        for k, (i, j) in enumerate(master.pairs):
            c[k] = p.cap[i, j] * p.tasks[i].weight
    elif criterion == "executed":
        for i in range(p.n_tasks):
            c[master.i_z0 + i] = float(p.tasks[i].weight)
    else:
        raise ValueError(f"critère inconnu : {criterion!r}")
    return c


def _objective_vector(master: _Master, spec: ObjectiveSpec) -> np.ndarray:
    """Dimensionless objective to minimise."""
    c = np.zeros(master.n_var)
    if spec.mode == "single":
        sense, crit = _CRIT_OF[spec.primary]
        lo, hi = master.ranges[crit]
        span = max(hi - lo, 1e-12)
        c += (_expr(master, crit) / span) * (1.0 if sense == "min" else -1.0)
    elif spec.mode == "weighted":
        for key, w in spec.weights.items():
            sense, crit = _CRIT_OF[key]
            lo, hi = master.ranges[crit]
            span = max(hi - lo, 1e-12)
            c += w * (_expr(master, crit) / span) * (1.0 if sense == "min" else -1.0)
    else:
        raise ValueError("le mode lexicographique est traité étape par étape.")
    if spec.deferral_penalty:
        lo, hi = master.ranges["executed"]
        span = max(hi - lo, 1e-12)
        c -= spec.deferral_penalty * (_expr(master, "executed") / span)
    return c


def _solve_master(
    master: _Master,
    c: np.ndarray,
    extra_rows: list[tuple[list[int], list[float], float, float]],
    time_limit_s: float,
) -> tuple[bool, np.ndarray | None, float, str]:
    rows = master.rows + extra_rows
    data: list[float] = []
    ri: list[int] = []
    ci: list[int] = []
    low: list[float] = []
    high: list[float] = []
    for r, (cols, vals, lo, hi) in enumerate(rows):
        for cc, vv in zip(cols, vals):
            ri.append(r)
            ci.append(cc)
            data.append(float(vv))
        low.append(lo)
        high.append(hi)
    A = coo_matrix((data, (ri, ci)), shape=(len(rows), master.n_var))

    integrality = np.zeros(master.n_var)
    integrality[: master.i_mu] = 1          # x and z are binary, mu is continuous
    lb = np.zeros(master.n_var)
    ub = np.ones(master.n_var)
    ub[master.i_mu] = np.inf

    out = robust_milp(c, A, low, high, integrality, lb, ub, time_limit_s)
    if not out.ok:
        reason = ("infaisabilité prouvée" if out.proven_infeasible
                  else "le solveur n'a pas conclu : " + " | ".join(out.attempts))
        return False, None, float("nan"), reason
    return True, out.x, out.fun, out.message


def _assignment_from_x(master: _Master, x: np.ndarray) -> dict[int, int | None]:
    out: dict[int, int | None] = {i: None for i in range(master.problem.n_tasks)}
    for k, (i, j) in enumerate(master.pairs):
        if x[k] > 0.5:
            out[i] = j
    return out


def _nogood(master: _Master, assignment: dict[int, int | None]
            ) -> tuple[list[int], list[float], float, float]:
    """``sum_{(i,j) in A} x_ij <= |A| - 1``: forbid exactly this assignment."""
    cols = [master.pair_index[(i, j)] for i, j in assignment.items() if j is not None]
    return (cols, [1.0] * len(cols), -np.inf, float(max(len(cols) - 1, 0)))


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def solve(
    problem: ProblemData,
    objective: ObjectiveSpec | None = None,
    time_limit_s: float = 30.0,
    maximize_executed_first: bool = True,
    exact_schedule: bool = True,
    max_iterations: int = 8,
    extra_constraints: list[tuple[str, str, float]] | None = None,
    prefer: dict[str, str] | None = None,
) -> Solution:
    """Solve the problem exactly (assignment MILP + scheduling MILP + no-good cuts).

    ``prefer`` maps task ids to the model they used in a previous plan.  It only
    breaks ties: each preferred pair gets a bonus of 1e-7 in the dimensionless
    objective, far below any real difference the user could care about, so that
    a re-optimisation does not shuffle tasks between equally good models.
    """
    objective = objective or ObjectiveSpec()
    t0 = time.perf_counter()
    reasons = problem.diagnose()

    try:
        master = _build_master(problem)
    except ValueError as exc:
        return Solution(
            method=BACKEND_NAME, status="MODEL_INVALID", placements=[],
            snapshot_date=problem.snapshot_date,
            infeasibility_reasons=[str(exc)],
        )

    if master.n_x == 0:
        return Solution(
            method=BACKEND_NAME, status="INFEASIBLE", placements=[],
            solve_time_s=time.perf_counter() - t0,
            snapshot_date=problem.snapshot_date,
            policy_description=problem.policy.describe(),
            infeasibility_reasons=reasons or [
                "Aucun couple (tâche, modèle) compatible : le problème est vide."],
            suggestions=suggest_relaxations(problem),
        )

    extra_rows: list[tuple[list[int], list[float], float, float]] = []
    log: list[str] = []

    # user-supplied epsilon constraints (Pareto generation)
    for crit, sense, bound in (extra_constraints or []):
        vec = _expr(master, crit)
        cols = [k for k in range(master.n_var) if vec[k] != 0.0]
        vals = [float(vec[k]) for k in cols]
        if sense == "<=":
            extra_rows.append((cols, vals, -np.inf, float(bound)))
        elif sense == ">=":
            extra_rows.append((cols, vals, float(bound), np.inf))
        else:
            raise ValueError(f"sens de contrainte invalide : {sense!r}")

    # ---- lexicographic stage 0: maximise the weighted executed tasks ------
    if maximize_executed_first:
        c0 = -_expr(master, "executed")
        ok, x0, f0, msg = _solve_master(master, c0, extra_rows, time_limit_s)
        if not ok:
            return Solution(
                method=BACKEND_NAME, status="INFEASIBLE", placements=[],
                solve_time_s=time.perf_counter() - t0,
                snapshot_date=problem.snapshot_date,
                policy_description=problem.policy.describe(),
                infeasibility_reasons=reasons or [
                    "Aucune affectation ne satisfait les contraintes "
                    f"(solveur : {msg})."],
                suggestions=suggest_relaxations(problem),
            )
        best_exec = -f0
        vec = _expr(master, "executed")
        cols = [k for k in range(master.n_var) if vec[k] != 0.0]
        extra_rows.append((cols, [float(vec[k]) for k in cols],
                           float(best_exec - 1e-6), np.inf))
        log.append(f"Étape 1 — tâches exécutées (pondérées par priorité) : {best_exec:g}")

    # ---- lexicographic chain or single/weighted objective -----------------
    stages: list[ObjectiveSpec]
    if objective.mode == "lexicographic":
        stages = [ObjectiveSpec(mode="single", primary=k, deferral_penalty=0.0)
                  for k in objective.priority_order]
    else:
        stages = [objective]

    incumbent: Solution | None = None
    incumbent_obj = math.inf
    status = "INFEASIBLE"
    iterations_used = 0
    unproven_cuts = 0
    cuts: list[tuple[list[int], list[float], float, float]] = []
    objective_involves_makespan = (
        (objective.mode == "single" and objective.primary == "min_makespan")
        or (objective.mode == "weighted" and "min_makespan" in objective.weights)
        or (objective.mode == "lexicographic" and "min_makespan" in objective.priority_order)
    )

    prefer_cols: list[int] = []
    for tid, mname in (prefer or {}).items():
        try:
            i, j = problem.task_index(tid), problem.model_index(mname)
        except KeyError:
            continue
        if (i, j) in master.pair_index:
            prefer_cols.append(master.pair_index[(i, j)])

    for s_idx, spec in enumerate(stages):
        c = _objective_vector(master, spec)
        for k in prefer_cols:
            c[k] -= 1e-7
        last_stage = s_idx == len(stages) - 1
        stage_best: float | None = None

        for it in range(max_iterations):
            iterations_used += 1
            ok, x, fval, msg = _solve_master(
                master, c, extra_rows + cuts, time_limit_s)
            if not ok:
                break
            if stage_best is None:
                stage_best = fval
            # The master optimum is a lower bound on the true objective of every
            # assignment not yet cut; cut assignments are covered by the
            # incumbent.  Once the bound reaches the incumbent, it is optimal.
            if incumbent is not None and fval >= incumbent_obj - 1e-9:
                status = "OPTIMAL" if status != "OPTIMAL" else status
                log.append(
                    f"Itération {it + 1} : la borne inférieure du maître "
                    f"({fval:.6f}) atteint la meilleure solution connue "
                    f"({incumbent_obj:.6f}) → optimalité prouvée.")
                break
            assignment = _assignment_from_x(master, x)
            mu_lb = float(x[master.i_mu])

            sol, sched_ok, sched_note = _materialise(
                problem, assignment, exact_schedule=exact_schedule,
                minimise="makespan", time_limit_s=time_limit_s)

            if not sched_ok:
                cuts.append(_nogood(master, assignment))
                unproven_cuts += 1
                log.append(
                    f"Itération {it + 1} : aucun ordonnancement trouvé pour cette "
                    f"affectation ({sched_note}) → coupe no-good ajoutée "
                    "(sans preuve d'infaisabilité en temps continu).")
                continue

            report = sol.audit(problem)
            if not report.satisfied:
                cuts.append(_nogood(master, assignment))
                unproven_cuts += 1
                log.append(
                    f"Itération {it + 1} : affectation rejetée par l'audit "
                    f"({', '.join(d['contrainte'] for d in report.violations())}) "
                    "→ coupe no-good ajoutée.")
                continue

            true_obj = _true_objective(sol, spec, master.ranges)
            if true_obj < incumbent_obj - 1e-12:
                incumbent, incumbent_obj = sol, true_obj
            # Optimality: if the objective does not involve the makespan, the
            # master's optimum is the global optimum.  If it does, we need the
            # lower bound to have caught up with the incumbent.
            if not objective_involves_makespan:
                status = "OPTIMAL"
                log.append(f"Itération {it + 1} : solution optimale prouvée "
                           "(l'objectif ne dépend pas du makespan).")
                break
            if mu_lb >= sol.makespan_s - 1e-6:
                status = "OPTIMAL"
                log.append(
                    f"Itération {it + 1} : borne inférieure de makespan "
                    f"{mu_lb:.1f} s atteinte par l'ordonnancement "
                    f"({sol.makespan_s:.1f} s) → optimalité prouvée.")
                break
            status = "FEASIBLE"
            cuts.append(_nogood(master, assignment))
            log.append(
                f"Itération {it + 1} : makespan réel {sol.makespan_s:.1f} s > "
                f"borne {mu_lb:.1f} s → exploration d'une autre affectation.")
        else:
            if incumbent is not None and status != "OPTIMAL":
                status = "FEASIBLE"
                log.append(
                    f"Budget d'itérations ({max_iterations}) épuisé : la solution "
                    "retournée est réalisable mais son optimalité n'est pas prouvée.")

        if incumbent is None:
            break
        if not last_stage and stage_best is not None:
            sense, crit = _CRIT_OF[spec.primary]
            vec = _expr(master, crit)
            cols = [k for k in range(master.n_var) if vec[k] != 0.0]
            vals = [float(vec[k]) for k in cols]
            raw = float(np.dot(vec, _x_of(master, incumbent, problem)))
            tol = objective.lex_tolerance
            if sense == "min":
                extra_rows.append((cols, vals, -np.inf, raw * (1 + tol) + 1e-9))
            else:
                extra_rows.append((cols, vals, raw * (1 - tol) - 1e-9, np.inf))
            log.append(f"Étape {s_idx + 2} — critère {crit} figé à "
                       f"{raw:.4g} (tolérance {tol:.0%}).")
            cuts = []
            incumbent_obj = math.inf

    elapsed = time.perf_counter() - t0

    if incumbent is None:
        return Solution(
            method=BACKEND_NAME, status="INFEASIBLE", placements=[],
            solve_time_s=elapsed, snapshot_date=problem.snapshot_date,
            policy_description=problem.policy.describe(),
            infeasibility_reasons=reasons or [
                "Aucune affectation ne satisfait simultanément le budget "
                "environnemental, les seuils de capacité, les délais, les "
                "dépendances et la limite de parallélisme."],
            suggestions=suggest_relaxations(problem),
            solver_log="\n".join(log),
            extra={"iterations": iterations_used},
        )

    if status == "OPTIMAL" and unproven_cuts:
        status = "FEASIBLE"
        log.append(
            f"{unproven_cuts} affectation(s) écartée(s) sans preuve formelle "
            "d'infaisabilité : la solution est réalisable et vérifiée, mais son "
            "optimalité globale n'est pas revendiquée.")
    incumbent.method = BACKEND_NAME + ("" if exact_schedule else " (ordonnancement heuristique)")
    incumbent.status = status
    incumbent.solve_time_s = elapsed
    incumbent.objective_value = incumbent_obj
    incumbent.solver_log = "\n".join(log)
    incumbent.policy_description = problem.policy.describe()
    incumbent.extra.update({
        "iterations": iterations_used,
        "n_nogood_cuts": len(cuts),
        "n_unproven_cuts": unproven_cuts,
        "ranges": master.ranges,
        "objective_mode": objective.mode,
        "objective_primary": objective.primary,
        "backend": "scipy_highs",
    })
    return incumbent


def _x_of(master: _Master, sol: Solution, problem: ProblemData) -> np.ndarray:
    x = np.zeros(master.n_var)
    for p in sol.placements:
        if p.deferred or p.model is None:
            continue
        i = problem.task_index(p.task_id)
        j = problem.model_index(p.model)
        x[master.pair_index[(i, j)]] = 1.0
        x[master.i_z0 + i] = 1.0
    x[master.i_mu] = sol.makespan_s
    return x


def _true_objective(sol: Solution, spec: ObjectiveSpec,
                    ranges: dict[str, tuple[float, float]]) -> float:
    """The dimensionless objective, recomputed from the realised solution."""
    def crit_value(crit: str) -> float:
        return {
            "energy": sol.total_energy_wh,
            "carbon": sol.total_carbon_g,
            "water": sol.total_water_ml,
            "makespan": sol.makespan_s,
            "capability": sum(p.capability * _w(p.priority) for p in sol.executed
                              if p.capability is not None),
            "executed": float(sol.weighted_executed),
        }[crit]

    total = 0.0
    items = ([(spec.primary, 1.0)] if spec.mode == "single"
             else list(spec.weights.items()))
    for key, w in items:
        sense, crit = _CRIT_OF[key]
        lo, hi = ranges[crit]
        span = max(hi - lo, 1e-12)
        total += w * crit_value(crit) / span * (1.0 if sense == "min" else -1.0)
    if spec.deferral_penalty:
        lo, hi = ranges["executed"]
        total -= spec.deferral_penalty * crit_value("executed") / max(hi - lo, 1e-12)
    return total


def _w(priority: str) -> int:
    from .problem import PRIORITY_LEVELS
    return PRIORITY_LEVELS[priority]


def _materialise(
    problem: ProblemData,
    assignment: dict[int, int | None],
    exact_schedule: bool,
    minimise: str,
    time_limit_s: float,
) -> tuple[Solution, bool, str]:
    """Turn an assignment into a scheduled :class:`Solution`."""
    note = ""
    if exact_schedule:
        res = schedule_exact(problem, assignment, minimise=minimise,
                             time_limit_s=min(time_limit_s, 20.0))
        if res.feasible:
            starts = compact(problem, assignment, res.starts)
            # The list rule works in continuous time and can occasionally beat a
            # grid-optimal schedule; keep whichever plan is shorter, so the
            # exact engine is never worse than the heuristic it is compared to.
            alt = schedule_fixed_assignment(problem, dict(assignment), method=BACKEND_NAME)
            alt_ok = alt.audit(problem).satisfied
            exact_makespan = max(
                (starts[i] + float(problem.time_s[i, assignment[i]]) for i in starts),
                default=0.0)
            schedule_source = "MILP d'ordonnancement exact + compaction"
            if alt_ok and alt.makespan_s < exact_makespan - 1e-9:
                starts = {problem.task_index(p.task_id): p.start_s
                          for p in alt.executed}
                schedule_source = "règle de liste (plus courte que la grille exacte)"
            placements = []
            ordered = sorted(starts.items(), key=lambda kv: (kv[1], kv[0]))
            for order, (i, s) in enumerate(ordered, start=1):
                placements.append(make_placement(
                    problem, i, assignment[i], start_s=s, order=order,
                    explanation=explain_choice(problem, i, assignment[i])))
            for i in range(problem.n_tasks):
                if i not in starts:
                    placements.append(make_placement(
                        problem, i, None,
                        explanation="Reportée : son exécution ne tient pas dans "
                                    "le budget ou la fenêtre de planification."))
            sol = Solution(
                method=BACKEND_NAME, status="FEASIBLE", placements=placements,
                snapshot_date=problem.snapshot_date,
            )
            sol.extra["schedule"] = {
                "exact": True, "delta_s": res.delta_s, "n_slots": res.n_slots,
                "solve_time_s": res.solve_time_s, "message": res.message,
                "grid_makespan_s": res.makespan_s, "source": schedule_source,
            }
            return sol, True, res.message
        # The grid model could not produce a schedule (too large, solver did not
        # conclude, or infeasible *on the grid*).  None of these is a proof in
        # continuous time, so the continuous list rule gets its chance.
        note = res.message

    sol = schedule_fixed_assignment(
        problem, assignment, method=BACKEND_NAME,
        explanation_fmt="")
    for p in sol.placements:
        if not p.deferred and p.model:
            i = problem.task_index(p.task_id)
            j = problem.model_index(p.model)
            p.explanation = explain_choice(problem, i, j)
    sol.extra["schedule"] = {"exact": False, "message":
                             note or "Ordonnancement par règle de liste (heuristique)."}
    report = sol.audit(problem)
    return sol, report.satisfied, note or "ordonnancement heuristique"


def suggest_relaxations(problem: ProblemData) -> list[str]:
    """Constraint changes that *could* restore feasibility - never applied automatically."""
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
                f"Porter le budget {C.ENV_LABELS[metric].lower()} à au moins "
                f"{need:.2f} {C.ENV_UNITS[metric]} : les seules tâches obligatoires "
                f"coûtent déjà ce montant (il manque {need - rem:.2f} "
                f"{C.ENV_UNITS[metric]})."
            )
    for i, t in enumerate(problem.tasks):
        if not problem.feasible_models(i):
            reasons = sorted({problem.incompatibility_reason.get((i, j), "?")
                              for j in range(problem.n_models)})
            out.append(
                f"Assouplir « {t.name} » : aucun modèle compatible "
                f"(seuil de capacité {t.min_capability:.0f}, "
                f"délai {t.deadline_s}, contexte {t.min_context_tokens:.0f}). "
                f"Causes : {'; '.join(reasons[:3])}."
            )
    mandatory = [t.name for t in problem.tasks if not t.deferrable]
    if mandatory:
        out.append(
            "Rendre reportable l'une des tâches obligatoires "
            f"({', '.join(mandatory[:4])}{'…' if len(mandatory) > 4 else ''}) "
            "libérerait du budget et de la capacité."
        )
    out.append(
        f"Augmenter le parallélisme autorisé (actuellement {problem.concurrency} "
        "tâche(s) simultanée(s)) raccourcirait le planning et aiderait à tenir "
        "les délais."
    )
    return out
