r"""Exact time-indexed scheduling MILP (HiGHS), for a *fixed* assignment.

Once the assignment is fixed, each task has a known duration :math:`p_i`, and
scheduling becomes a parallel-machine problem with release dates, precedence
and deadlines.  It is modelled exactly, on a time grid of step :math:`\Delta`:

.. math::

   y_{it} &\in \{0,1\}: \text{task } i \text{ starts in slot } t,\quad
     t = 0,\dots,T \\
   \sum_t y_{it} &= 1 && \forall i \\
   y_{it} &= 0 \text{ if } t\Delta < a_i \text{ or } t\Delta + p_i > d_i
     && \text{(release dates, deadlines)} \\
   \sum_i \sum_{t' = t - \lceil p_i/\Delta\rceil + 1}^{t} y_{it'} &\le W
     && \forall t \quad \text{(at most } W \text{ tasks at once)} \\
   \sum_t t\Delta\, y_{it} &\ge \sum_t t\Delta\, y_{kt} + p_k
     && \forall k \in \mathrm{pred}(i) \\
   M &\ge \sum_t t\Delta\, y_{it} + p_i && \forall i

Minimising :math:`M` gives the shortest makespan; minimising
:math:`\sum_i w_i u_i` with :math:`u_i \ge \text{end}_i - d_i` gives the least
weighted tardiness.

**Two honest caveats, enforced in code.**

1. Start times are restricted to multiples of :math:`\Delta`, so the result is
   optimal *among* :math:`\Delta`-aligned schedules.  With the default
   :math:`\Delta = 1\,\mathrm{s}` and task durations of tens of seconds the
   restriction is immaterial, and :math:`\Delta` is always reported.
2. Durations are rounded **up** to a whole number of slots.  The schedule is
   therefore never optimistic: a deadline reported as met is met in continuous
   time too.

If the model would exceed ``max_variables`` binaries the function declines and
says so, instead of hanging; the caller then falls back to the list rule and the
timeline is labelled heuristic.
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
from scipy.sparse import coo_matrix

from ..optimization.highs_utils import robust_milp
from ..optimization.problem import ProblemData

DEFAULT_MAX_VARIABLES = 60_000


@dataclasses.dataclass
class ScheduleResult:
    feasible: bool
    starts: dict[int, float]
    makespan_s: float
    total_tardiness_s: float
    delta_s: float
    n_slots: int
    solve_time_s: float
    exact: bool
    message: str = ""


def _grid(problem: ProblemData, durations: dict[int, float],
          target_slots: int = 400) -> tuple[float, int, float]:
    """Choose the time step and horizon of the grid.

    No schedule ever needs more than ``max(arrival, end of reservations) +
    sum(durations)`` seconds (everything serial after the last release), so that
    is the continuous horizon.  Deadlines later than it are irrelevant and must
    not stretch the grid.  The *number of slots* must then also absorb the
    round-up of every duration to whole slots - otherwise a serial schedule that
    exists in continuous time would not fit on the grid.
    """
    total = sum(durations.values())
    arrivals = [problem.tasks[i].arrival_s for i in durations]
    reserved_end = max((e for _, e in problem.reserved_intervals), default=0.0)
    release = max(max(arrivals, default=0.0), reserved_end)
    horizon = max(release + total, 1.0)
    delta = 1.0
    if horizon / delta > target_slots:
        delta = max(1.0, math.ceil(horizon / target_slots))
    n_slots = (int(math.ceil(release / delta))
               + sum(int(math.ceil(d / delta)) for d in durations.values()) + 1)
    return delta, n_slots, n_slots * delta


def _reserved_in_slot(problem: ProblemData, t: int, delta: float) -> int:
    """Number of reserved intervals overlapping slot ``[t*delta, (t+1)*delta)``."""
    a, b = t * delta, (t + 1) * delta
    return sum(1 for s, e in problem.reserved_intervals if s < b and e > a)


def schedule_exact(
    problem: ProblemData,
    assignment: dict[int, int | None],
    minimise: str = "makespan",
    time_limit_s: float = 20.0,
    max_variables: int = DEFAULT_MAX_VARIABLES,
) -> ScheduleResult:
    """Exact Δ-aligned schedule of the tasks that ``assignment`` executes."""
    t0 = time.perf_counter()
    executed = [i for i, j in assignment.items() if j is not None]
    if not executed:
        return ScheduleResult(True, {}, 0.0, 0.0, 1.0, 0, 0.0, True,
                              "Aucune tâche à ordonnancer.")

    durations = {i: float(problem.time_s[i, assignment[i]]) for i in executed}
    delta, T, horizon = _grid(problem, durations)
    n = len(executed)
    n_y = n * T
    n_var = n_y + 1 + (n if minimise == "tardiness" else 0)
    if n_y > max_variables:
        return ScheduleResult(
            False, {}, float("nan"), float("nan"), delta, T,
            time.perf_counter() - t0, False,
            f"Modèle d'ordonnancement exact trop grand ({n_y} variables binaires "
            f"pour {n} tâches × {T} créneaux > {max_variables}). "
            "Repli sur la règle de liste (ordonnancement heuristique).",
        )

    pos = {i: k for k, i in enumerate(executed)}
    slots = {i: int(math.ceil(durations[i] / delta)) for i in executed}

    def vy(i: int, t: int) -> int:
        return pos[i] * T + t

    i_mk = n_y
    i_tard = n_y + 1

    # ---- bounds: forbidden slots are fixed to 0 ---------------------------
    lb_v = np.zeros(n_var)
    ub_v = np.ones(n_var)
    ub_v[i_mk] = horizon + max(durations.values()) + delta
    if minimise == "tardiness":
        ub_v[i_tard:i_tard + n] = horizon + max(durations.values()) + delta
    lb_v[i_mk] = 0.0

    any_slot = {i: 0 for i in executed}
    for i in executed:
        t_arr = problem.tasks[i].arrival_s
        dl = problem.tasks[i].deadline_s
        for t in range(T):
            start = t * delta
            bad = start + 1e-9 < t_arr
            if dl is not None and start + durations[i] > dl + 1e-9:
                bad = True
            if bad:
                ub_v[vy(i, t)] = 0.0
            else:
                any_slot[i] += 1
        if any_slot[i] == 0:
            return ScheduleResult(
                False, {}, float("nan"), float("nan"), delta, T,
                time.perf_counter() - t0, False,
                f"Tâche « {problem.tasks[i].name} » : aucun créneau de la grille ne "
                "respecte à la fois sa date d'arrivée et son délai avec ce modèle.",
            )

    rows: list[tuple[list[int], list[float], float, float]] = []

    # exactly one start per executed task
    for i in executed:
        rows.append(([vy(i, t) for t in range(T)], [1.0] * T, 1.0, 1.0))

    # concurrency at each slot
    for t in range(T):
        cols: list[int] = []
        vals: list[float] = []
        for i in executed:
            for tp in range(max(0, t - slots[i] + 1), t + 1):
                cols.append(vy(i, tp))
                vals.append(1.0)
        if cols:
            # slots held by tasks already running are not available
            free = float(problem.concurrency) - _reserved_in_slot(problem, t, delta)
            rows.append((cols, vals, -np.inf, max(free, 0.0)))

    # precedence: start_i - start_k >= p_k
    by_id = {t.task_id: k for k, t in enumerate(problem.tasks)}
    for i in executed:
        for dep in problem.tasks[i].depends_on:
            k = by_id.get(dep)
            if k is None or k not in pos:
                continue
            cols = [vy(i, t) for t in range(T)] + [vy(k, t) for t in range(T)]
            vals = [t * delta for t in range(T)] + [-t * delta for t in range(T)]
            rows.append((cols, vals, durations[k], np.inf))

    # makespan >= end_i
    for i in executed:
        cols = [i_mk] + [vy(i, t) for t in range(T)]
        vals = [1.0] + [-(t * delta) for t in range(T)]
        rows.append((cols, vals, durations[i], np.inf))

    # tardiness
    if minimise == "tardiness":
        for i in executed:
            dl = problem.tasks[i].deadline_s
            if dl is None:
                rows.append(([i_tard + pos[i]], [1.0], 0.0, 0.0))
                continue
            cols = [i_tard + pos[i]] + [vy(i, t) for t in range(T)]
            vals = [1.0] + [-(t * delta) for t in range(T)]
            rows.append((cols, vals, durations[i] - dl, np.inf))

    data: list[float] = []
    ri: list[int] = []
    ci: list[int] = []
    low: list[float] = []
    high: list[float] = []
    for r, (cols, vals, lo, hi) in enumerate(rows):
        for cc, vv in zip(cols, vals):
            ri.append(r)
            ci.append(cc)
            data.append(vv)
        low.append(lo)
        high.append(hi)
    A = coo_matrix((data, (ri, ci)), shape=(len(rows), n_var))

    c = np.zeros(n_var)
    # Canonical tie-break: among schedules of equal makespan, start every task as
    # early as possible (priority-weighted).  Start times differ by whole slots
    # (>= delta), and the tie-break weighs at most 1e-6 * sum(starts) < delta, so
    # it can never trade a shorter makespan for earlier starts.
    eps = 1e-6
    for i in executed:
        w = float(problem.tasks[i].weight)
        for t in range(T):
            c[vy(i, t)] += eps * w * t * delta / max(len(executed), 1)
    if minimise == "makespan":
        c[i_mk] = 1.0
    else:
        for i in executed:
            c[i_tard + pos[i]] = float(problem.tasks[i].weight)
        c[i_mk] = 1e-4   # tie-break towards shorter schedules

    integrality = np.zeros(n_var)
    integrality[:n_y] = 1

    out = robust_milp(c, A, low, high, integrality, lb_v, ub_v, time_limit_s)
    elapsed = time.perf_counter() - t0

    if out.proven_infeasible:
        # Infeasible *on the grid*.  Because durations are rounded up and starts
        # restricted to multiples of delta, this does not prove that no
        # continuous-time schedule exists: report it as non-exact so the caller
        # tries the continuous list rule before deciding anything.
        return ScheduleResult(
            False, {}, float("nan"), float("nan"), delta, T, elapsed, False,
            f"Aucun ordonnancement sur la grille de {delta:g} s ne respecte les "
            "délais (durées arrondies au créneau supérieur) ; ce n'est pas une "
            "preuve d'infaisabilité en temps continu.",
        )
    if not out.ok:
        # No proof either way: report "not exact" so the caller falls back to a
        # schedule it can verify, instead of cutting a possibly optimal plan.
        return ScheduleResult(
            False, {}, float("nan"), float("nan"), delta, T, elapsed, False,
            "Le solveur n'a pas pu conclure sur le modèle d'ordonnancement "
            f"({' | '.join(out.attempts)}). Repli sur la règle de liste.",
        )

    x = out.x
    starts: dict[int, float] = {}
    for i in executed:
        best_t = int(np.argmax([x[vy(i, t)] for t in range(T)]))
        starts[i] = best_t * delta
    makespan = max(starts[i] + durations[i] for i in executed)
    tard = sum(
        max(starts[i] + durations[i] - problem.tasks[i].deadline_s, 0.0)
        for i in executed if problem.tasks[i].deadline_s is not None
    )
    return ScheduleResult(True, starts, float(makespan), float(tard), delta, T,
                          elapsed, True,
                          f"Ordonnancement exact sur une grille de {delta:g} s "
                          f"({T} créneaux).")


def compact(
    problem: ProblemData,
    assignment: dict[int, int | None],
    starts: dict[int, float],
) -> dict[int, float]:
    """Left-shift a schedule in continuous time, keeping its task order.

    Tasks are re-timed in the order of their grid start; each starts at the
    earliest instant that respects its release date, the end of its
    predecessors and the parallelism limit.  Since every task's continuous
    duration is no longer than its rounded grid duration, and earlier tasks only
    move earlier, the set of tasks running at any instant can only shrink - so
    no task ever starts later than in the grid schedule, and every deadline met
    on the grid is still met.  (Proof sketch in docs/METHODOLOGY.md.)
    """
    by_id = {t.task_id: k for k, t in enumerate(problem.tasks)}
    order = sorted(starts, key=lambda i: (starts[i], i))
    placed: list[tuple[float, float]] = list(problem.reserved_intervals)
    out: dict[int, float] = {}
    ends: dict[int, float] = {}
    W = max(1, problem.concurrency)
    for i in order:
        d = float(problem.time_s[i, assignment[i]])
        base = problem.tasks[i].arrival_s
        for dep in problem.tasks[i].depends_on:
            k = by_id.get(dep)
            if k in ends:
                base = max(base, ends[k])
        candidates = sorted({base} | {e for _, e in placed if e > base})
        chosen = None
        for t in candidates:
            # concurrency is piecewise constant and only increases at starts,
            # so it suffices to check t itself and every placed start in (t, t+d)
            checkpoints = [t] + [s for s, _ in placed if t < s < t + d]
            if all(sum(1 for s, e in placed if s <= c < e) < W for c in checkpoints):
                chosen = t
                break
        if chosen is None:            # cannot happen; keep the grid start
            chosen = starts[i]
        chosen = min(chosen, starts[i])
        out[i] = chosen
        ends[i] = chosen + d
        placed.append((chosen, chosen + d))
    return out
