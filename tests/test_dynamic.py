"""Dynamic re-optimisation."""

from __future__ import annotations

import pytest

from src.evaluation.benchmark import apply_event
from src.optimization.problem import Task
from src.simulation.dynamic import DynamicSimulator


@pytest.fixture()
def sim(catalog, scenario):
    s = DynamicSimulator(scenario["tasks"], catalog, scenario["budgets"],
                         concurrency=scenario["concurrency"], time_limit_s=20)
    s.start()
    return s


def _frozen_snapshot(sim):
    return {tid: (f.placement.model, f.placement.start_s, f.placement.end_s)
            for tid, f in sim.frozen.items()}


def test_initial_plan_optimal(sim):
    assert sim.plan.status == "OPTIMAL"
    assert sim.audit().satisfied


def test_frozen_tasks_never_change(sim, catalog):
    sim.advance(30)
    frozen = _frozen_snapshot(sim)
    assert frozen, "à t = 30 s au moins une tâche est terminée ou en cours"
    sim.add_task(Task(task_id="U01", name="Urgence", task_type="writing", output_tokens=1000,
                      min_capability=50, priority="critical", arrival_s=30, deadline_s=400,
                      deferrable=False))
    sim.set_budget("energy", 15.0)
    for tid, (m, a, b) in frozen.items():
        p = next(p for p in sim.plan.placements if p.task_id == tid)
        assert (p.model, p.start_s, p.end_s) == (m, a, b)
    assert sim.audit().satisfied


def test_urgent_task_is_executed(sim):
    sim.advance(30)
    sim.add_task(Task(task_id="U01", name="Urgence", task_type="writing", output_tokens=1000,
                      min_capability=50, priority="critical", arrival_s=30, deadline_s=400,
                      deferrable=False))
    p = next(p for p in sim.plan.placements if p.task_id == "U01")
    assert not p.deferred and p.start_s >= 30 - 1e-6 and p.end_s <= 400 + 1e-6


def test_budget_cut_defers_and_reports_shift(sim):
    sim.advance(30)
    ev = sim.set_budget("energy", 13.0)
    assert sim.plan.feasible
    assert sim.queue()
    assert ev.shifted["energy"] > 0
    assert sim.plan.total_energy_wh <= 13.0 + 1e-6
    assert sim.audit().satisfied


def test_unavailable_model_not_used_for_pending(sim):
    sim.advance(30)
    pending = [p for p in sim.plan.executed if sim.state_of(p.task_id) == "pending"]
    model = pending[0].model
    sim.set_model_unavailable(model)
    for p in sim.plan.executed:
        if sim.state_of(p.task_id) == "pending":
            assert p.model != model


def test_infeasible_event_keeps_previous_plan(sim):
    before = {p.task_id for p in sim.plan.placements}
    sim.set_budget("energy", 0.01)
    assert sim.plan.extra.get("kept_previous_plan")
    assert {p.task_id for p in sim.plan.placements} == before


def test_scenario_events_replay(catalog, scenario):
    s = DynamicSimulator(scenario["tasks"], catalog, scenario["budgets"],
                         concurrency=scenario["concurrency"], time_limit_s=20)
    s.start()
    for ev in scenario["dynamic_events"]:
        apply_event(s, ev)
    assert len(s.history) == 1 + len(scenario["dynamic_events"])
    assert s.audit().satisfied
