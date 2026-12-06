"""A defensive wrapper around :func:`scipy.optimize.milp` (HiGHS).

During development, HiGHS as shipped with SciPy 1.17.1 returned
``status 4 - "Solve error"`` on a perfectly feasible scheduling model, and the
outcome depended only on the *order of the columns*: the same model with the
columns reversed, or with presolve disabled, solved to proven optimality.

Treating that error as "infeasible" would have been a correctness bug - the
decomposition would have cut away the true optimum (it did, before this module
existed: see ``docs/TEST_REPORT.md``, "problèmes détectés et corrigés").  So
every MILP in the project goes through :func:`robust_milp`, which

1. tries the model as built, with presolve;
2. on any status other than *optimal* (0) or *infeasible* (2), retries with
   presolve disabled;
3. then retries with the columns in reverse order;

and reports infeasibility **only** when HiGHS actually proves it (status 2).
If every attempt fails without a proof, the caller is told the solver could not
conclude - and must fall back to something it can verify rather than cutting.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csc_matrix

STATUS_OPTIMAL = 0
STATUS_LIMIT = 1
STATUS_INFEASIBLE = 2
STATUS_UNBOUNDED = 3
STATUS_OTHER = 4


@dataclasses.dataclass
class MilpOutcome:
    ok: bool                    # a solution vector is available
    proven_infeasible: bool     # HiGHS proved infeasibility
    x: np.ndarray | None
    fun: float
    status: int
    message: str
    attempts: list[str]


def robust_milp(
    c: np.ndarray,
    A,
    low,
    high,
    integrality: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    time_limit_s: float = 30.0,
) -> MilpOutcome:
    """Solve ``min c.x  s.t.  low <= A x <= high,  lb <= x <= ub`` with retries."""
    c = np.asarray(c, dtype=float)
    A = csc_matrix(A)
    n = c.shape[0]
    attempts: list[str] = []
    last = None

    plans = [
        ("presolve", np.arange(n), True),
        ("sans presolve", np.arange(n), False),
        ("colonnes inversées", np.arange(n)[::-1], True),
    ]
    for label, perm, presolve in plans:
        Ap = A[:, perm]
        res = milp(
            c=c[perm],
            constraints=LinearConstraint(Ap, low, high),
            integrality=np.asarray(integrality)[perm],
            bounds=(np.asarray(lb)[perm], np.asarray(ub)[perm]),
            options={"time_limit": float(time_limit_s), "presolve": presolve},
        )
        attempts.append(f"{label}: status {res.status} ({res.message})")
        last = res
        if res.status == STATUS_OPTIMAL and res.x is not None:
            x = np.empty(n)
            x[perm] = np.asarray(res.x)
            return MilpOutcome(True, False, x, float(res.fun), res.status,
                               str(res.message), attempts)
        if res.status == STATUS_INFEASIBLE:
            return MilpOutcome(False, True, None, float("nan"), res.status,
                               str(res.message), attempts)
        if res.status == STATUS_LIMIT and res.x is not None:
            # time limit reached with an incumbent: usable, but not proven optimal
            x = np.empty(n)
            x[perm] = np.asarray(res.x)
            return MilpOutcome(True, False, x, float(res.fun), res.status,
                               str(res.message), attempts)

    return MilpOutcome(False, False, None, float("nan"),
                       int(last.status) if last is not None else STATUS_OTHER,
                       str(last.message) if last is not None else "aucune tentative",
                       attempts)
