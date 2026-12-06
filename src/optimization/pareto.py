r"""Pareto front generation by the epsilon-constraint method, with a non-domination check.

To expose the real trade-offs instead of asserting them, one criterion is
optimised while the others are bounded:

.. math::

   \min_{x}\; \text{energy}(x) \quad \text{s.t.} \quad
     \text{capability}(x) \ge \varepsilon_q,\;\; \text{makespan}(x) \le \varepsilon_t

The bound :math:`\varepsilon` is swept across its achievable interval; each
solve yields one candidate point.  Because every solve is an exact
:math:`\varepsilon`-constrained optimum, each point is Pareto-optimal for the
sub-problem - but duplicates and weakly dominated points can still appear (two
different :math:`\varepsilon` can return the same solution).  They are removed
by :func:`non_dominated`, which is applied before anything is displayed.

**No point is ever fabricated.** If a given :math:`\varepsilon` makes the
instance infeasible, that :math:`\varepsilon` simply produces no point, and the
sweep reports how many of its solves failed.

Four named strategies are also produced, each as a genuine solve with its own
objective, so the "ecological / balanced / quality / performance" cards in the
UI are real optima and not relabelled copies of one another.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .. import config as C
from . import milp
from .problem import ObjectiveSpec, ProblemData
from .solution import Solution


@dataclasses.dataclass
class ParetoPoint:
    label: str
    energy_wh: float
    carbon_g: float
    water_ml: float
    makespan_s: float
    weighted_capability: float
    mean_capability: float
    n_executed: int
    n_deferred: int
    epsilon: float | None
    solution: Solution

    def vector(self) -> tuple[float, float, float]:
        """(energy, -capability, makespan): all three to be minimised."""
        return (self.energy_wh, -self.weighted_capability, self.makespan_s)


def _point(label: str, sol: Solution, epsilon: float | None = None) -> ParetoPoint:
    return ParetoPoint(
        label=label,
        energy_wh=sol.total_energy_wh,
        carbon_g=sol.total_carbon_g,
        water_ml=sol.total_water_ml,
        makespan_s=sol.makespan_s,
        weighted_capability=sol.weighted_mean_capability,
        mean_capability=sol.mean_capability,
        n_executed=sol.n_executed,
        n_deferred=sol.n_deferred,
        epsilon=epsilon,
        solution=sol,
    )


def dominates(a: ParetoPoint, b: ParetoPoint, tol: float = 1e-9) -> bool:
    """``a`` dominates ``b``: at least as good everywhere, strictly better somewhere."""
    va, vb = a.vector(), b.vector()
    if a.n_executed < b.n_executed:
        return False
    better_anywhere = a.n_executed > b.n_executed
    for x, y in zip(va, vb):
        if np.isnan(x) or np.isnan(y):
            return False
        if x > y + tol:
            return False
        if x < y - tol:
            better_anywhere = True
    return better_anywhere


def non_dominated(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Keep only the non-dominated points (duplicates collapsed)."""
    keep: list[ParetoPoint] = []
    for p in points:
        if any(dominates(q, p) for q in points if q is not p):
            continue
        if any(abs(p.energy_wh - q.energy_wh) < 1e-9
               and abs((p.weighted_capability or 0) - (q.weighted_capability or 0)) < 1e-9
               and abs(p.makespan_s - q.makespan_s) < 1e-9
               for q in keep):
            continue
        keep.append(p)
    return sorted(keep, key=lambda q: q.energy_wh)


def verify_non_domination(points: list[ParetoPoint]) -> tuple[bool, list[str]]:
    """Explicit check that a set presented as a Pareto front really is one."""
    problems: list[str] = []
    for p in points:
        for q in points:
            if p is q:
                continue
            if dominates(q, p):
                problems.append(
                    f"« {p.label} » est dominé par « {q.label} » "
                    f"(énergie {q.energy_wh:.3f} ≤ {p.energy_wh:.3f}, "
                    f"capacité {q.weighted_capability:.1f} ≥ {p.weighted_capability:.1f}, "
                    f"temps {q.makespan_s:.1f} ≤ {p.makespan_s:.1f})"
                )
    return (not problems), problems


# --------------------------------------------------------------------------- #
# Named strategies
# --------------------------------------------------------------------------- #

STRATEGIES = {
    "ecological": ("Écologique", ObjectiveSpec(mode="single", primary="min_energy")),
    "quality": ("Orientée qualité", ObjectiveSpec(mode="single", primary="max_capability")),
    "performance": ("Orientée performance", ObjectiveSpec(mode="single", primary="min_makespan")),
    "balanced": ("Équilibrée", ObjectiveSpec(
        mode="weighted",
        weights={"min_energy": 0.4, "max_capability": 0.35, "min_makespan": 0.25},
    )),
}


def named_strategies(
    problem: ProblemData,
    time_limit_s: float = 20.0,
) -> list[ParetoPoint]:
    """Solve the four named strategies, each as a real optimisation."""
    out: list[ParetoPoint] = []
    for key, (label, spec) in STRATEGIES.items():
        sol = milp.solve(problem, spec, time_limit_s=time_limit_s)
        if sol.feasible:
            out.append(_point(label, sol))
    return out


# --------------------------------------------------------------------------- #
# Epsilon-constraint sweep
# --------------------------------------------------------------------------- #

def epsilon_sweep(
    problem: ProblemData,
    primary: str = "min_energy",
    constrained: str = "capability",
    n_points: int = 8,
    time_limit_s: float = 15.0,
) -> tuple[list[ParetoPoint], dict]:
    """Sweep a lower/upper bound on ``constrained`` while optimising ``primary``.

    Returns the raw points and a diagnostics dict (how many solves failed, the
    epsilon range used).  ``constrained`` is ``"capability"`` (a lower bound on
    the priority-weighted capability) or one of ``"energy"``, ``"carbon"``,
    ``"water"``, ``"makespan"`` (an upper bound).
    """
    # 1. Find the achievable interval of the constrained criterion.
    probe_specs = {
        "capability": ObjectiveSpec(mode="single", primary="max_capability"),
        "energy": ObjectiveSpec(mode="single", primary="min_energy"),
        "carbon": ObjectiveSpec(mode="single", primary="min_carbon"),
        "water": ObjectiveSpec(mode="single", primary="min_water"),
        "makespan": ObjectiveSpec(mode="single", primary="min_makespan"),
    }
    if constrained not in probe_specs:
        raise ValueError(f"critère contraint inconnu : {constrained!r}")

    def value(sol: Solution) -> float:
        return {
            "capability": sol.weighted_mean_capability,
            "energy": sol.total_energy_wh,
            "carbon": sol.total_carbon_g,
            "water": sol.total_water_ml,
            "makespan": sol.makespan_s,
        }[constrained]

    base = milp.solve(problem, ObjectiveSpec(mode="single", primary=primary),
                       time_limit_s=time_limit_s)
    ext = milp.solve(problem, probe_specs[constrained], time_limit_s=time_limit_s)
    if not base.feasible or not ext.feasible:
        return [], {"error": "instance infaisable : aucun front à tracer",
                    "n_failed": n_points}

    v_base, v_ext = value(base), value(ext)
    lo, hi = min(v_base, v_ext), max(v_base, v_ext)
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-9:
        return ([_point("Optimum unique", base)],
                {"note": "Les deux critères atteignent leur optimum sur la même "
                         "solution : il n'y a pas de compromis à exposer.",
                 "epsilon_min": lo, "epsilon_max": hi, "n_failed": 0})

    sense = ">=" if constrained == "capability" else "<="
    scale_crit = constrained if constrained != "capability" else "capability"

    points: list[ParetoPoint] = []
    n_failed = 0
    for eps in np.linspace(lo, hi, max(n_points, 2)):
        if constrained == "capability":
            # the capability expression in the master is a priority-weighted
            # *sum*; convert the weighted-mean bound to the equivalent sum bound
            total_w = sum(t.weight for t in problem.tasks)
            bound = eps * total_w
        else:
            bound = float(eps)
        sol = milp.solve(
            problem, ObjectiveSpec(mode="single", primary=primary),
            time_limit_s=time_limit_s,
            extra_constraints=[(scale_crit, sense, bound)],
        )
        if sol.feasible:
            points.append(_point(f"ε({constrained}) = {eps:.3g}", sol, epsilon=float(eps)))
        else:
            n_failed += 1

    diag = {"epsilon_min": float(lo), "epsilon_max": float(hi),
            "n_requested": int(max(n_points, 2)), "n_failed": n_failed,
            "primary": primary, "constrained": constrained}
    return points, diag


def build_front(
    problem: ProblemData,
    n_points: int = 8,
    time_limit_s: float = 15.0,
) -> dict:
    """Named strategies + epsilon sweep, filtered to the verified Pareto front."""
    named = named_strategies(problem, time_limit_s=time_limit_s)
    swept, diag = epsilon_sweep(problem, n_points=n_points, time_limit_s=time_limit_s)
    allp = named + swept
    front = non_dominated(allp)
    ok, issues = verify_non_domination(front)
    return {
        "named": named,
        "swept": swept,
        "all": allp,
        "front": front,
        "diagnostics": diag,
        "non_domination_verified": ok,
        "non_domination_issues": issues,
    }


def front_to_records(points: list[ParetoPoint]) -> list[dict]:
    return [{
        "Stratégie": p.label,
        "Énergie (Wh)": round(p.energy_wh, 4),
        "Carbone (gCO2e)": round(p.carbon_g, 4),
        "Eau (mL)": round(p.water_ml, 3),
        "Temps total (s)": round(p.makespan_s, 1),
        "Capacité pondérée": None if np.isnan(p.weighted_capability) else round(p.weighted_capability, 2),
        "Tâches exécutées": p.n_executed,
        "Tâches reportées": p.n_deferred,
        "Méthode": p.solution.method,
    } for p in points]
