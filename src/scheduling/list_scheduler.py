"""List scheduling for a *fixed* assignment.

The exact optimiser schedules and assigns simultaneously inside CP-SAT.  The
baselines, by construction, only choose a model per task; they still need a
schedule so that makespan, deadlines and the concurrency limit can be compared
on the same footing.  This module provides that schedule with a classical
priority list rule:

* a task becomes *ready* once its release time has passed and all of its
  predecessors have finished;
* among the ready tasks, the highest priority weight starts first, ties broken
  by earliest deadline, then by shortest duration (EDD / SPT tie-breaks);
* at most ``concurrency`` tasks run simultaneously; a task starts as soon as a
  slot frees up.

This rule is a *heuristic*: it is not claimed to minimise the makespan.  Its
only job is to turn an assignment into a verifiable timeline.  A task whose
deadline it cannot meet is reported as late by :meth:`Solution.audit` rather
than being deferred behind the user's back - which is what keeps the baseline
comparison meaningful.
"""

from __future__ import annotations

from ..optimization.problem import ProblemData
from ..optimization.solution import Solution, make_placement


def schedule_fixed_assignment(
    problem: ProblemData,
    assignment: dict[int, int | None],
    method: str,
    explanation_fmt: str = "",
) -> Solution:
    """Build a :class:`Solution` from ``{task_index: model_index or None}``."""
    by_id = {t.task_id: i for i, t in enumerate(problem.tasks)}
    assignment = dict(assignment)

    executed = {i for i, j in assignment.items() if j is not None}

    # Drop any task whose predecessor is not executed (propagated to fixpoint).
    changed = True
    while changed:
        changed = False
        for i in sorted(executed):
            for dep in problem.tasks[i].depends_on:
                k = by_id.get(dep)
                if k is None or k not in executed:
                    executed.discard(i)
                    assignment[i] = None
                    changed = True
                    break

    preds = {i: [by_id[d] for d in problem.tasks[i].depends_on if d in by_id]
             for i in executed}

    starts: dict[int, float] = {}
    ends: dict[int, float] = {}
    # Tasks already running when the plan is (re)computed hold a slot until
    # they finish; they are represented with a negative pseudo-index.
    running: list[tuple[float, int]] = [
        (e, -1 - k) for k, (s_, e) in enumerate(problem.reserved_intervals)]
    unscheduled = set(executed)
    now = min([problem.tasks[i].arrival_s for i in executed] or [0.0])
    now = min(now, min((s_ for s_, _ in problem.reserved_intervals), default=now))
    W = max(1, problem.concurrency)
    guard = 0
    max_iter = 8 * (len(executed) + 1) + 64

    def earliest_start(i: int) -> float:
        base = problem.tasks[i].arrival_s
        for k in preds[i]:
            if k not in ends:
                return float("inf")
            base = max(base, ends[k])
        return base

    def sort_key(i: int):
        t = problem.tasks[i]
        return (-t.weight,
                t.deadline_s if t.deadline_s is not None else float("inf"),
                problem.time_s[i, assignment[i]],
                i)

    while unscheduled and guard < max_iter:
        guard += 1
        # Start every ready task we have capacity for.
        progressed = True
        while progressed:
            progressed = False
            ready = sorted(
                (i for i in unscheduled if earliest_start(i) <= now + 1e-9),
                key=sort_key,
            )
            for i in ready:
                if len(running) >= W:
                    break
                dur = float(problem.time_s[i, assignment[i]])
                starts[i] = now
                ends[i] = now + dur
                running.append((ends[i], i))
                unscheduled.discard(i)
                progressed = True
            if progressed:
                continue
            break

        if not unscheduled:
            break

        # Advance the clock to the next event.
        candidates: list[float] = [e for e, _ in running if e > now + 1e-9]
        for i in unscheduled:
            es = earliest_start(i)
            if es > now + 1e-9 and es != float("inf"):
                candidates.append(es)
        if not candidates:
            if running:
                candidates = [max(e for e, _ in running)]
            else:
                break   # unreachable tasks (should not happen: cycles are rejected)
        now = min(candidates)
        # drop tasks (and reservations) that have finished by the new time
        running = [(e, i) for e, i in running if e > now + 1e-9]

    placements = []
    for order, (i, s) in enumerate(sorted(starts.items(), key=lambda kv: (kv[1], kv[0])),
                                   start=1):
        placements.append(make_placement(
            problem, i, assignment[i], start_s=s, order=order,
            explanation=explanation_fmt,
        ))
    for i in range(problem.n_tasks):
        if i not in starts:
            js = problem.feasible_models(i)
            reason = ("aucun modèle compatible" if not js
                      else "non retenue par cette stratégie")
            placements.append(make_placement(
                problem, i, None,
                explanation=f"Non exécutée par cette stratégie : {reason}.",
            ))

    return Solution(
        method=method, status="FEASIBLE", placements=placements,
        snapshot_date=problem.snapshot_date,
        policy_description=problem.policy.describe(),
    )
