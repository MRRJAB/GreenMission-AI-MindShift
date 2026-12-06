"""Optimisation engine: exactness, constraints, infeasibility, baselines."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tests.conftest import make_task
from src import config as C
from src.mathematical_models.uncertainty import robust
from src.optimization import baselines, engine, exhaustive, milp, scipy_milp
from src.optimization.problem import Budgets, ObjectiveSpec, build_problem, tasks_from_json, tasks_to_json, tasks_from_records, Task
from src.evaluation.benchmark import synthetic_workflow


def _value(sol, obj):
    return {"min_energy": sol.total_energy_wh, "min_carbon": sol.total_carbon_g,
            "min_water": sol.total_water_ml,
            "max_capability": sol.weighted_mean_capability}[obj]


# ------------------------------------------------------------------ exactness
@pytest.mark.parametrize("seed", [11, 12, 13, 14])
@pytest.mark.parametrize("obj", ["min_energy", "min_carbon", "min_water", "max_capability"])
def test_milp_matches_exhaustive(small_catalog, seed, obj):
    tasks = synthetic_workflow(4, seed=seed, dependency_prob=0.3)
    p0 = build_problem(tasks, small_catalog, concurrency=2)
    g = baselines.greedy(p0)
    budget = Budgets(energy_wh=g.total_energy_wh * 0.85) if seed % 2 else Budgets()
    prob = build_problem(tasks, small_catalog, budgets=budget, concurrency=2)
    spec = ObjectiveSpec(mode="single", primary=obj)
    m = milp.solve(prob, spec, time_limit_s=20)
    e = exhaustive.solve(prob, spec)
    assert m.feasible == e.feasible
    if m.feasible:
        assert m.weighted_executed == e.weighted_executed
        assert _value(m, obj) == pytest.approx(_value(e, obj), rel=1e-6, abs=1e-9)
        assert m.audit(prob).satisfied


def test_assignment_cross_check_scipy(catalog, scenario):
    prob = build_problem(scenario["tasks"], catalog, budgets=scenario["budgets"], concurrency=2)
    a = milp.solve(prob, time_limit_s=20)
    b = scipy_milp.solve(prob, ObjectiveSpec(mode="single", primary="min_energy"))
    assert a.total_energy_wh == pytest.approx(b.total_energy_wh, rel=1e-6)


# ------------------------------------------------------------------ constraints
@pytest.fixture(scope="module")
def scen_problem(catalog, scenario):
    return build_problem(scenario["tasks"], catalog, budgets=scenario["budgets"],
                         concurrency=scenario["concurrency"])


@pytest.fixture(scope="module")
def scen_solution(scen_problem):
    return milp.solve(scen_problem, time_limit_s=30)


def test_scenario_optimal_and_audited(scen_problem, scen_solution):
    assert scen_solution.status == "OPTIMAL"
    rep = scen_solution.audit(scen_problem)
    assert rep.satisfied, rep.violations()
    assert len(rep.details) >= 9


def test_each_task_has_one_compatible_model(scen_problem, scen_solution):
    seen = set()
    for p in scen_solution.placements:
        assert p.task_id not in seen
        seen.add(p.task_id)
        if not p.deferred:
            i, j = scen_problem.task_index(p.task_id), scen_problem.model_index(p.model)
            assert scen_problem.compatible[i, j]
            assert p.capability >= p.min_capability - 1e-9
    assert seen == {t.task_id for t in scen_problem.tasks}


def test_dependencies_deadlines_concurrency(scen_problem, scen_solution):
    end = {p.task_id: p.end_s for p in scen_solution.executed}
    start = {p.task_id: p.start_s for p in scen_solution.executed}
    for t in scen_problem.tasks:
        if t.task_id in start:
            for d in t.depends_on:
                assert d in end and end[d] <= start[t.task_id] + 1e-6
            if t.deadline_s is not None:
                assert end[t.task_id] <= t.deadline_s + 1e-6
            assert start[t.task_id] >= t.arrival_s - 1e-6
    events = sorted({x for p in scen_solution.executed for x in (p.start_s, p.end_s)})
    for a, b in zip(events, events[1:]):
        mid = (a + b) / 2
        running = sum(1 for p in scen_solution.executed if p.start_s <= mid < p.end_s)
        assert running <= scen_problem.concurrency


def test_minimum_energy_is_lower_bound_of_baselines(scen_problem, scen_solution):
    for base in (baselines.always_powerful(scen_problem), baselines.greedy(scen_problem)):
        if base.audit(scen_problem).satisfied and base.n_executed == scen_solution.n_executed:
            assert scen_solution.total_energy_wh <= base.total_energy_wh + 1e-9


def test_always_powerful_violates_budget_and_audit_says_so(scen_problem):
    b1 = baselines.always_powerful(scen_problem)
    rep = b1.audit(scen_problem)
    assert not rep.satisfied
    assert any("Budget" in v["contrainte"] for v in rep.violations())


def test_tight_budget_defers_low_priority_first(catalog, scenario):
    prob = build_problem(scenario["tasks"], catalog, budgets=Budgets(energy_wh=12.0),
                         concurrency=scenario["concurrency"])
    sol = milp.solve(prob, time_limit_s=30)
    assert sol.feasible and sol.audit(prob).satisfied
    deferred = {p.task_id for p in sol.deferred}
    assert deferred, "un budget de 12 Wh doit forcer au moins un report"
    mandatory = {t.task_id for t in scenario["tasks"] if not t.deferrable}
    assert not deferred & mandatory
    greedy = baselines.greedy(prob)
    assert not greedy.audit(prob).satisfied


def test_infeasible_budget_is_reported_with_reasons(catalog, scenario):
    prob = build_problem(scenario["tasks"], catalog, budgets=Budgets(energy_wh=0.5),
                         concurrency=scenario["concurrency"])
    sol = milp.solve(prob, time_limit_s=20)
    assert not sol.feasible
    assert sol.infeasibility_reasons
    assert any("Budget" in r or "budget" in r for r in sol.infeasibility_reasons + prob.diagnose())
    assert sol.suggestions


def test_unavailable_model_never_used(catalog, scenario, scen_solution):
    used = scen_solution.models_used[0]
    prob = build_problem(scenario["tasks"], catalog, budgets=scenario["budgets"],
                         unavailable_models=[used], concurrency=scenario["concurrency"])
    sol = milp.solve(prob, time_limit_s=20)
    assert used not in sol.models_used


def test_no_compatible_model_reported(catalog):
    t = make_task("X", ttype="coding", cap=99.9, deferrable=False)
    prob = build_problem([t], catalog)
    assert any("aucun modèle compatible" in m for m in prob.diagnose())
    assert not milp.solve(prob).feasible


def test_out_of_range_length_not_compatible(catalog):
    single = [r for r in catalog if len(r.lengths) == 1]
    t = make_task("L", ttype="factual_qa", tokens=1500, cap=0.0)
    prob = build_problem([t], single)
    assert not prob.compatible.any()
    assert "hors de l'intervalle" in next(iter(prob.incompatibility_reason.values()))
    prob2 = build_problem([t], single, allow_extrapolation=True)
    assert prob2.compatible.any()


def test_robust_costs_dominate_nominal(catalog, scenario, scen_problem):
    rob = build_problem(scenario["tasks"], catalog, budgets=scenario["budgets"],
                        policy=robust(1.0), concurrency=scenario["concurrency"])
    assert (rob.env >= scen_problem.env - 1e-12).all()
    assert (rob.time_s[np.isfinite(rob.time_s)] >= scen_problem.time_s[np.isfinite(rob.time_s)] - 1e-9).all()


def test_weighted_and_lexicographic_objectives(scen_problem):
    w = milp.solve(scen_problem, ObjectiveSpec(mode="weighted",
                   weights={"min_energy": 0.5, "max_capability": 0.5}), time_limit_s=20)
    lex = milp.solve(scen_problem, ObjectiveSpec(mode="lexicographic",
                     priority_order=("min_energy", "max_capability")), time_limit_s=20)
    e = milp.solve(scen_problem, ObjectiveSpec(mode="single", primary="min_energy"), time_limit_s=20)
    q = milp.solve(scen_problem, ObjectiveSpec(mode="single", primary="max_capability"), time_limit_s=20)
    for s in (w, lex, e, q):
        assert s.feasible and s.audit(scen_problem).satisfied
    assert e.total_energy_wh <= w.total_energy_wh + 1e-9 <= q.total_energy_wh + 1e-6
    assert lex.total_energy_wh <= e.total_energy_wh * 1.01 + 1e-9
    assert lex.weighted_mean_capability >= e.weighted_mean_capability - 1e-6


def test_objective_spec_validation():
    with pytest.raises(ValueError):
        ObjectiveSpec(mode="weighted")
    with pytest.raises(ValueError):
        ObjectiveSpec(mode="single", primary="max_bonheur")
    s = ObjectiveSpec(mode="weighted", weights={"min_energy": 2, "max_capability": 2})
    assert sum(s.weights.values()) == pytest.approx(1.0)


def test_engine_backends(scen_problem):
    av = engine.available_backends()
    assert av["milp"]["available"]
    if not av["cpsat"]["available"]:
        assert av["cpsat"]["reason"]
    for b in ("milp_fast", "greedy", "always_powerful"):
        assert engine.optimize(scen_problem, backend=b).placements


# ------------------------------------------------------------------ tasks & I/O
def test_task_validation():
    with pytest.raises(ValueError):
        make_task("A", ttype="poésie")
    with pytest.raises(ValueError):
        make_task("A", prio="urgentissime")
    with pytest.raises(ValueError):
        make_task("A", tokens=0)
    with pytest.raises(ValueError):
        make_task("A", cap=120)
    with pytest.raises(ValueError):
        make_task("A", arrival_s=10, deadline_s=5)


def test_duplicate_ids_and_cycles(catalog):
    with pytest.raises(ValueError):
        build_problem([make_task("A"), make_task("A")], catalog)
    a = make_task("A", depends_on=("B",))
    b = make_task("B", depends_on=("A",))
    prob = build_problem([a, b], catalog)
    assert any("cycle" in m for m in prob.diagnose())


def test_json_and_csv_round_trip(scenario):
    tasks = scenario["tasks"]
    again = tasks_from_json(tasks_to_json(tasks))
    assert [t.as_dict() for t in again] == [t.as_dict() for t in tasks]
    rows = []
    for t in tasks:
        d = t.as_dict()
        d["depends_on"] = ";".join(d["depends_on"])
        d["deadline_s"] = "" if d["deadline_s"] is None else d["deadline_s"]
        rows.append({k: ("" if v is None else str(v)) for k, v in d.items()})
    back = tasks_from_records(rows)
    assert [t.depends_on for t in back] == [t.depends_on for t in tasks]
    assert [t.deadline_s for t in back] == [t.deadline_s for t in tasks]
