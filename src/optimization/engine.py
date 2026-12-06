"""Single entry point for every solver, so callers never pick a backend by hand.

Backends
--------

``milp`` (default)
    Exact: assignment MILP solved by HiGHS through :func:`scipy.optimize.milp`,
    plus the exact time-indexed scheduling MILP and logic-based Benders cuts.
    See :mod:`src.optimization.milp`.

``milp_fast``
    The same exact assignment MILP, but the timeline is produced by the list
    rule instead of the scheduling MILP.  Used for the large scaling runs; every
    result it produces is labelled "ordonnancement heuristique".

``cpsat``
    OR-Tools CP-SAT, when the machine can load it.  On a machine whose
    application-control policy blocks unsigned native libraries (Windows error
    4551) the import fails; :func:`available_backends` then reports it as
    unavailable with the reason, and nothing silently degrades.

``exhaustive``
    Brute-force enumeration, for verifying the MILP on small instances.

``greedy`` / ``always_powerful``
    The two reference strategies of the evaluation.
"""

from __future__ import annotations

from .. import config as C
from . import baselines, cpsat, exhaustive, milp
from .problem import ObjectiveSpec, ProblemData
from .solution import Solution

BACKENDS = {
    "milp": "MILP exact (SciPy/HiGHS) + ordonnancement exact",
    "milp_fast": "MILP exact (SciPy/HiGHS) + ordonnancement par règle de liste",
    "cpsat": "OR-Tools CP-SAT",
    "exhaustive": "Recherche exhaustive (vérification)",
    "greedy": "Baseline 2 — Greedy par tâche",
    "always_powerful": "Baseline 1 — Always Powerful",
}

DEFAULT_BACKEND = "milp"


def available_backends() -> dict[str, dict]:
    """Which backends can run here, and why not when they cannot."""
    out: dict[str, dict] = {}
    for key, label in BACKENDS.items():
        if key == "cpsat":
            out[key] = {
                "label": label,
                "available": cpsat.is_available(),
                "reason": "" if cpsat.is_available() else cpsat.unavailable_reason(),
            }
        else:
            out[key] = {"label": label, "available": True, "reason": ""}
    return out


def optimize(
    problem: ProblemData,
    objective: ObjectiveSpec | None = None,
    backend: str = DEFAULT_BACKEND,
    time_limit_s: float = 30.0,
    **kwargs,
) -> Solution:
    """Solve ``problem`` with ``backend`` and return a :class:`Solution`."""
    if backend not in BACKENDS:
        raise ValueError(f"backend inconnu : {backend!r}. Disponibles : {sorted(BACKENDS)}")

    if backend == "milp":
        return milp.solve(problem, objective, time_limit_s=time_limit_s,
                          exact_schedule=True, **kwargs)
    if backend == "milp_fast":
        return milp.solve(problem, objective, time_limit_s=time_limit_s,
                          exact_schedule=False, **kwargs)
    if backend == "cpsat":
        return cpsat.solve(problem, objective, time_limit_s=time_limit_s, **kwargs)
    if backend == "exhaustive":
        return exhaustive.solve(problem, objective, **kwargs)
    if backend == "greedy":
        metric = kwargs.pop("metric", "energy")
        return baselines.greedy(problem, metric=metric)
    return baselines.always_powerful(problem, **kwargs)
