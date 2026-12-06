"""Schedulers and Pareto front."""

from __future__ import annotations

import pytest

from src.optimization import milp, pareto
from src.optimization.problem import build_problem
from src.scheduling.exact_scheduler import compact, schedule_exact
from src.scheduling.list_scheduler import schedule_fixed_assignment


@pytest.fixture(scope="module")
def setup(catalog, scenario):
    prob = build_problem(scenario["tasks"], catalog, budgets=scenario["budgets"],
                         concurrency=scenario["concurrency"])
    sol = milp.solve(prob, time_limit_s=30)
    assignment = {prob.task_index(p.task_id): (None if p.deferred else prob.model_index(p.model))
                  for p in sol.placements}
    return prob, sol, assignment


def test_list_schedule_feasible(setup):
    prob, _, assignment = setup
    s = schedule_fixed_assignment(prob, assignment, method="test")
    assert s.audit(prob).satisfied


def test_exact_schedule_not_worse_than_list(setup):
    prob, _, assignment = setup
    lst = schedule_fixed_assignment(prob, assignment, method="test")
    res = schedule_exact(prob, assignment, time_limit_s=20)
    assert res.feasible
    starts = compact(prob, assignment, res.starts)
    ends = [starts[i] + prob.time_s[i, j] for i, j in assignment.items() if j is not None]
    assert max(ends) <= lst.makespan_s + res.delta_s + 1e-6


def test_engine_keeps_best_schedule(setup):
    prob, sol, assignment = setup
    lst = schedule_fixed_assignment(prob, assignment, method="test")
    assert sol.makespan_s <= lst.makespan_s + 1e-6


def test_reserved_intervals_respected(catalog, scenario):
    prob = build_problem(scenario["tasks"][:3], catalog, concurrency=1,
                         reserved_intervals=[(0.0, 50.0)])
    sol = milp.solve(prob, time_limit_s=20)
    assert sol.feasible
    assert all(p.start_s >= 50.0 - 1e-6 for p in sol.executed)


def test_pareto_front_non_dominated(setup):
    prob, _, _ = setup
    fr = pareto.build_front(prob, n_points=5, time_limit_s=15)
    assert fr["front"]
    assert fr["non_domination_verified"], fr["non_domination_issues"]
    for a in fr["front"]:
        for b in fr["front"]:
            assert not pareto.dominates(a, b) or a is b
    for p in fr["all"]:
        if p not in fr["front"]:
            assert any(pareto.dominates(q, p) or q.vector() == p.vector() for q in fr["front"])


def test_dominates_definition(setup):
    prob, sol, _ = setup
    a = pareto._point("a", sol)
    import dataclasses
    b = dataclasses.replace(a, energy_wh=a.energy_wh + 1.0)
    assert pareto.dominates(a, b)
    assert not pareto.dominates(b, a)
    assert not pareto.dominates(a, a)
