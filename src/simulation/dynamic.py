"""Dynamic re-optimisation: what happens when the world changes mid-plan.

The simulator keeps a clock and a current plan.  At any instant every task is in
exactly one state:

* ``done``     - it started and finished before the clock: frozen, its estimated
  footprint is *spent* and counted against the budget;
* ``running``  - it started but has not finished: also frozen (rule: **a running
  task is never interrupted nor moved to another model**), its whole estimated
  footprint is committed, and it keeps holding an execution slot until it ends;
* ``pending``  - scheduled in the future: free to be re-planned;
* ``deferred`` - in the waiting queue: free to be re-planned, and visibly listed.

An event (new task, budget cut, model outage, deadline or quality change) only
ever re-optimises the *pending* and *deferred* tasks, with the remaining budget
``B - spent - committed`` and with the running tasks' slots reserved.  The new
plan is then compared, task by task, with the previous one.

Savings are accounted honestly
------------------------------

Deferring a task is not a saving: the work still has to be done later.  Every
report therefore separates

* **économie réelle à charge équivalente** - the difference with a reference plan
  *on the same executed tasks*;
* **consommation décalée** - the estimated footprint of the tasks sitting in the
  deferral queue, computed on their cheapest compatible model.  It is listed as
  owed, never subtracted from the bill.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Iterable

import numpy as np
import pandas as pd

from .. import config as C
from ..data.catalog import ModelRecord
from ..mathematical_models.uncertainty import NOMINAL, UncertaintyPolicy
from ..optimization import engine
from ..optimization.problem import Budgets, ObjectiveSpec, Task, build_problem
from ..optimization.solution import Solution, TaskPlacement

STATES = ("done", "running", "pending", "deferred")


@dataclasses.dataclass
class FrozenTask:
    """A task the simulator may no longer change (done or running)."""

    placement: TaskPlacement
    state: str                          # "done" or "running"


@dataclasses.dataclass
class SimEvent:
    kind: str
    time_s: float
    description: str
    plan_before: Solution | None
    plan_after: Solution
    diff: pd.DataFrame
    spent: dict[str, float]
    committed: dict[str, float]
    shifted: dict[str, float]
    explanation: str

    def summary(self) -> dict:
        p = self.plan_after
        return {
            "Événement": self.kind,
            "Instant (s)": round(self.time_s, 1),
            "Description": self.description,
            "Statut": p.status,
            "Tâches replanifiées": int((self.diff["Changement"] != "inchangée").sum())
            if not self.diff.empty else 0,
            "Énergie dépensée (Wh)": round(self.spent["energy"], 4),
            "Énergie engagée (Wh)": round(self.committed["energy"], 4),
            "Énergie planifiée (Wh)": round(p.total_energy_wh, 4),
            "Énergie décalée (Wh)": round(self.shifted["energy"], 4),
            "Tâches en file d'attente": p.n_deferred,
        }


class DynamicSimulator:
    """Event-driven re-optimisation of a workflow."""

    def __init__(
        self,
        tasks: Iterable[Task],
        catalog: list[ModelRecord],
        budgets: Budgets,
        objective: ObjectiveSpec | None = None,
        policy: UncertaintyPolicy = NOMINAL,
        concurrency: int = C.DEFAULT_CONCURRENCY,
        backend: str = engine.DEFAULT_BACKEND,
        time_limit_s: float = 20.0,
        estimation_method: str = "physical",
    ):
        self.tasks: dict[str, Task] = {t.task_id: copy.deepcopy(t) for t in tasks}
        self.catalog = catalog
        self.budgets = copy.deepcopy(budgets)
        self.objective = objective or ObjectiveSpec(mode="single", primary="min_energy")
        self.policy = policy
        self.concurrency = concurrency
        self.backend = backend
        self.time_limit_s = time_limit_s
        self.estimation_method = estimation_method
        self.unavailable: set[str] = set()
        self.now_s = 0.0
        self.frozen: dict[str, FrozenTask] = {}
        self.plan: Solution | None = None
        self.history: list[SimEvent] = []

    # ------------------------------------------------------------------ state
    def state_of(self, task_id: str) -> str:
        if task_id in self.frozen:
            return self.frozen[task_id].state
        if self.plan is not None:
            for p in self.plan.placements:
                if p.task_id == task_id:
                    return "deferred" if p.deferred else "pending"
        return "pending"

    def _footprint(self, states: tuple[str, ...]) -> dict[str, float]:
        out = {m: 0.0 for m in C.ENV_METRICS}
        for f in self.frozen.values():
            if f.state in states:
                out["energy"] += f.placement.energy_wh
                out["carbon"] += f.placement.carbon_g
                out["water"] += f.placement.water_ml
        return out

    @property
    def spent(self) -> dict[str, float]:
        return self._footprint(("done",))

    @property
    def committed(self) -> dict[str, float]:
        return self._footprint(("running",))

    def _refresh_frozen(self) -> None:
        """Freeze tasks of the current plan that have started by ``now_s``."""
        if self.plan is None:
            return
        for p in self.plan.placements:
            if p.deferred or p.start_s is None:
                continue
            if p.task_id in self.frozen and self.frozen[p.task_id].state == "done":
                continue
            if p.end_s is not None and p.end_s <= self.now_s + 1e-9:
                self.frozen[p.task_id] = FrozenTask(p, "done")
            elif p.start_s <= self.now_s + 1e-9:
                self.frozen[p.task_id] = FrozenTask(p, "running")

    # --------------------------------------------------------------- planning
    def _replan(self, kind: str, description: str) -> SimEvent:
        before = self.plan
        self._refresh_frozen()

        free = [t for tid, t in self.tasks.items() if tid not in self.frozen]
        # A free task may depend on a frozen one: that dependency is satisfied
        # (done) or will be (running).  Encode it as a release time instead.
        sub_tasks: list[Task] = []
        for t in free:
            t2 = copy.deepcopy(t)
            release = max(t2.arrival_s, self.now_s)
            kept_deps = []
            for dep in t2.depends_on:
                if dep in self.frozen:
                    release = max(release, self.frozen[dep].placement.end_s or 0.0)
                elif dep in self.tasks:
                    kept_deps.append(dep)
            t2.depends_on = tuple(kept_deps)
            if t2.deadline_s is not None and t2.deadline_s <= release:
                # The deadline has already passed: the task can no longer be on
                # time.  It is kept, made reportable, and flagged.
                t2.notes = (t2.notes + " | délai dépassé avant replanification").strip(" |")
                t2.deadline_s = None
                t2.deferrable = True
            t2.arrival_s = release
            sub_tasks.append(t2)

        spent, committed = self.spent, self.committed
        sub_budgets = dataclasses.replace(
            self.budgets,
            consumed_energy_wh=self.budgets.consumed_energy_wh + spent["energy"] + committed["energy"],
            consumed_carbon_g=self.budgets.consumed_carbon_g + spent["carbon"] + committed["carbon"],
            consumed_water_ml=self.budgets.consumed_water_ml + spent["water"] + committed["water"],
        )
        reserved = [(max(f.placement.start_s, self.now_s), f.placement.end_s)
                    for f in self.frozen.values() if f.state == "running"]

        if sub_tasks:
            problem = build_problem(
                sub_tasks, self.catalog, budgets=sub_budgets, policy=self.policy,
                unavailable_models=self.unavailable,
                estimation_method=self.estimation_method,
                concurrency=self.concurrency, reserved_intervals=reserved,
            )
            kwargs = {}
            if self.backend in ("milp", "milp_fast") and before is not None:
                kwargs["prefer"] = {p.task_id: p.model for p in before.placements
                                    if not p.deferred and p.model
                                    and p.task_id not in self.frozen}
            sub_plan = engine.optimize(problem, self.objective, backend=self.backend,
                                       time_limit_s=self.time_limit_s, **kwargs)
            self._last_problem = problem
        else:
            sub_plan = Solution(method="—", status="OPTIMAL", placements=[],
                                snapshot_date=str(self.catalog[0].snapshot_date.date()))
            self._last_problem = None
        self._last_subplan = sub_plan

        # full plan = frozen placements + re-optimised free placements
        merged = [f.placement for f in self.frozen.values()] + list(sub_plan.placements)
        plan = Solution(
            method=sub_plan.method, status=sub_plan.status, placements=merged,
            objective_value=sub_plan.objective_value, solve_time_s=sub_plan.solve_time_s,
            snapshot_date=sub_plan.snapshot_date, policy_description=sub_plan.policy_description,
            infeasibility_reasons=sub_plan.infeasibility_reasons,
            suggestions=sub_plan.suggestions, solver_log=sub_plan.solver_log,
            extra=dict(sub_plan.extra),
        )
        if not sub_plan.feasible and sub_tasks:
            # Keep the previous plan for the free tasks, so nothing vanishes, and
            # say so loudly.
            plan.extra["kept_previous_plan"] = True
            if before is not None:
                prev_free = [p for p in before.placements if p.task_id not in self.frozen]
                plan.placements = [f.placement for f in self.frozen.values()] + prev_free

        self.plan = plan
        shifted = self._shifted_footprint(plan)
        diff = compare_plans(before, plan, self)
        explanation = self._explain(kind, before, plan, diff, shifted)
        ev = SimEvent(kind, self.now_s, description, before, plan, diff,
                      spent, committed, shifted, explanation)
        self.history.append(ev)
        return ev

    def _shifted_footprint(self, plan: Solution) -> dict[str, float]:
        """Footprint *owed* by the deferral queue (cheapest compatible model)."""
        out = {m: 0.0 for m in C.ENV_METRICS}
        prob = getattr(self, "_last_problem", None)
        if prob is None:
            return out
        for p in plan.deferred:
            try:
                i = prob.task_index(p.task_id)
            except KeyError:
                continue
            js = prob.feasible_models(i) or list(range(prob.n_models))
            for metric in C.ENV_METRICS:
                axis = prob.metric_axis(metric)
                out[metric] += float(min(prob.env_mean[i, j, axis] for j in js))
        return out

    def _explain(self, kind, before, after, diff, shifted) -> str:
        lines = [f"**{kind}** à t = {self.now_s:.1f} s."]
        if after.extra.get("kept_previous_plan"):
            lines.append("⚠️ Aucune replanification réalisable : le plan précédent est "
                         "conservé pour les tâches non démarrées. Causes : "
                         + "; ".join(after.infeasibility_reasons[:3]))
        n_done = sum(1 for f in self.frozen.values() if f.state == "done")
        n_run = sum(1 for f in self.frozen.values() if f.state == "running")
        lines.append(f"{n_done} tâche(s) terminée(s) et {n_run} en cours sont figées "
                     "(jamais modifiées).")
        rem = {m: self.budgets.remaining(m) for m in C.ENV_METRICS}
        for m in self.budgets.active_metrics():
            lim = self.budgets.limit(m)
            used = self.spent[m] + self.committed[m]
            lines.append(f"Budget {C.ENV_LABELS[m].lower()} : {used:.2f} déjà dépensé/engagé "
                         f"sur {lim:.2f} {C.ENV_UNITS[m]}.")
        if not diff.empty:
            changed = diff[diff["Changement"] != "inchangée"]
            if len(changed):
                lines.append(f"{len(changed)} tâche(s) replanifiée(s) : "
                             + "; ".join(f"{r['Tâche']} ({r['Changement']})"
                                         for _, r in changed.head(6).iterrows()))
            else:
                lines.append("Aucune tâche n'a changé de modèle ni de statut.")
        if after.n_deferred:
            lines.append(
                f"{after.n_deferred} tâche(s) en file d'attente. Consommation **décalée** "
                f"(pas économisée) : {shifted['energy']:.3f} Wh à prévoir plus tard.")
        return "\n\n".join(lines)

    # ------------------------------------------------------------------ events
    def start(self) -> SimEvent:
        """Initial plan at t = 0."""
        self.now_s = 0.0
        return self._replan("Plan initial", "Première optimisation du workflow.")

    def advance(self, seconds: float) -> SimEvent:
        """Let time pass: tasks that finish become done, those that start run."""
        if seconds < 0:
            raise ValueError("Le temps ne peut pas reculer.")
        self.now_s += seconds
        self._refresh_frozen()
        return self._replan("Avancement du temps",
                            f"Le temps avance de {seconds:.1f} s (t = {self.now_s:.1f} s).")

    def complete_next(self) -> SimEvent:
        """Jump to the end of the next task that finishes."""
        if self.plan is None:
            raise RuntimeError("Lancez d'abord start().")
        ends = [p.end_s for p in self.plan.executed
                if p.end_s is not None and p.end_s > self.now_s + 1e-9]
        if not ends:
            return self._replan("Aucune tâche à terminer", "Toutes les tâches sont terminées.")
        target = min(ends)
        self.now_s = target
        self._refresh_frozen()
        done = [p.task_name for p in self.plan.executed
                if p.end_s is not None and abs(p.end_s - target) < 1e-6]
        return self._replan("Tâche terminée",
                            f"Fin de « {', '.join(done)} » à t = {target:.1f} s.")

    def add_task(self, task: Task) -> SimEvent:
        if task.task_id in self.tasks:
            raise ValueError(f"Identifiant déjà utilisé : {task.task_id}")
        task = copy.deepcopy(task)
        task.arrival_s = max(task.arrival_s, self.now_s)
        self.tasks[task.task_id] = task
        urgency = "urgente" if task.priority in ("critical", "high") else "standard"
        return self._replan("Nouvelle tâche",
                            f"Arrivée de la tâche {urgency} « {task.name} » "
                            f"({task.task_type}, {task.output_tokens} tokens, "
                            f"priorité {task.priority}).")

    def set_budget(self, metric: str, value: float | None) -> SimEvent:
        old = self.budgets.limit(metric)
        setattr(self.budgets, {"energy": "energy_wh", "carbon": "carbon_g",
                               "water": "water_ml"}[metric], value)
        return self._replan("Budget modifié",
                            f"Budget {C.ENV_LABELS[metric].lower()} : {old} → {value} "
                            f"{C.ENV_UNITS[metric]}.")

    def set_model_unavailable(self, model: str, unavailable: bool = True) -> SimEvent:
        if unavailable:
            self.unavailable.add(model)
        else:
            self.unavailable.discard(model)
        running_on_it = [f.placement.task_name for f in self.frozen.values()
                         if f.state == "running" and f.placement.model == model]
        note = ""
        if running_on_it and unavailable:
            note = (f" Les tâches déjà en cours sur ce modèle "
                    f"({', '.join(running_on_it)}) se terminent normalement (règle : "
                    "une tâche démarrée n'est jamais interrompue).")
        return self._replan("Modèle indisponible" if unavailable else "Modèle rétabli",
                            f"{model} {'indisponible' if unavailable else 'de nouveau disponible'}."
                            + note)

    def set_deadline(self, task_id: str, deadline_s: float | None) -> SimEvent:
        t = self.tasks[task_id]
        if task_id in self.frozen:
            raise ValueError(f"« {t.name} » est déjà {self.frozen[task_id].state} : "
                             "son délai ne peut plus être modifié.")
        old = t.deadline_s
        t.deadline_s = deadline_s
        return self._replan("Délai modifié",
                            f"Délai de « {t.name} » : {old} → {deadline_s} s.")

    def set_quality(self, task_id: str, min_capability: float) -> SimEvent:
        t = self.tasks[task_id]
        if task_id in self.frozen:
            raise ValueError(f"« {t.name} » est déjà {self.frozen[task_id].state} : "
                             "son exigence de qualité ne peut plus être modifiée.")
        old = t.min_capability
        t.min_capability = float(min_capability)
        return self._replan("Exigence de qualité modifiée",
                            f"Seuil de capacité de « {t.name} » : {old:.0f} → "
                            f"{min_capability:.0f}.")

    def add_workload(self, tasks: Iterable[Task]) -> SimEvent:
        names = []
        for task in tasks:
            if task.task_id in self.tasks:
                raise ValueError(f"Identifiant déjà utilisé : {task.task_id}")
            task = copy.deepcopy(task)
            task.arrival_s = max(task.arrival_s, self.now_s)
            self.tasks[task.task_id] = task
            names.append(task.name)
        return self._replan("Hausse de charge",
                            f"{len(names)} tâche(s) supplémentaire(s) : {', '.join(names)}.")

    # --------------------------------------------------------------- auditing
    def audit(self):
        """Audit of the current plan as a whole.

        * the re-optimised part is audited against its own sub-problem (which
          already accounts for the spent/committed budget and the slots held by
          running tasks);
        * frozen tasks are checked to be byte-for-byte identical to the plan in
          which they were frozen;
        * the full budget of the window is checked on spent + committed + planned.
        """
        from ..optimization.solution import ConstraintReport
        rep = ConstraintReport(satisfied=True)
        sub = getattr(self, "_last_subplan", None)
        prob = getattr(self, "_last_problem", None)
        if sub is not None and prob is not None and sub.placements:
            sub_rep = sub.audit(prob)
            for d in sub_rep.details:
                rep.add("[replanifié] " + d["contrainte"], d["respectée"], d["détail"],
                        d["valeur"], d["limite"])
        # frozen tasks never modified
        changed = []
        if self.plan is not None:
            current = {p.task_id: p for p in self.plan.placements}
            for tid, f in self.frozen.items():
                q = current.get(tid)
                if q is None or q.model != f.placement.model or q.start_s != f.placement.start_s:
                    changed.append(tid)
        rep.add("Tâches terminées / en cours inchangées", not changed,
                "Aucune tâche figée n'a été modifiée." if not changed
                else f"Tâches figées modifiées : {changed}")
        for m in self.budgets.active_metrics():
            lim = self.budgets.limit(m)
            # planned = what the *current* plan will still spend on free tasks
            # (this is the kept previous plan when the re-optimisation failed)
            key = {"energy": "energy_wh", "carbon": "carbon_g", "water": "water_ml"}[m]
            planned = sum(getattr(p, key) for p in (self.plan.executed if self.plan else [])
                          if p.task_id not in self.frozen)
            total = self.spent[m] + self.committed[m] + planned
            rep.add(f"Budget {C.ENV_LABELS[m].lower()} (fenêtre complète)", total <= lim + 1e-6,
                    f"dépensé {self.spent[m]:.3f} + engagé {self.committed[m]:.3f} + "
                    f"planifié {planned:.3f} = {total:.3f} / {lim:.3f} {C.ENV_UNITS[m]}",
                    value=total, limit=lim)
        return rep

    # --------------------------------------------------------------- reporting
    def queue(self) -> list[dict]:
        """The deferral queue, explicitly identifiable."""
        if self.plan is None:
            return []
        return [{"ID": p.task_id, "Tâche": p.task_name, "Priorité": p.priority,
                 "Type": C.TASK_TYPES[p.task_type]["label"],
                 "Motif": p.explanation} for p in self.plan.deferred]

    def timeline(self) -> pd.DataFrame:
        if self.plan is None:
            return pd.DataFrame()
        rows = []
        for p in self.plan.placements:
            rows.append({
                "ID": p.task_id, "Tâche": p.task_name,
                "LLM": p.model or "file d'attente",
                "Début (s)": p.start_s, "Fin (s)": p.end_s,
                "État": self.state_of(p.task_id),
                "Énergie (Wh)": p.energy_wh, "Priorité": p.priority,
            })
        return pd.DataFrame(rows)


def compare_plans(before: Solution | None, after: Solution,
                  sim: DynamicSimulator | None = None) -> pd.DataFrame:
    """Task-by-task difference between two plans."""
    if before is None:
        rows = []
        for p in after.placements:
            rows.append({"ID": p.task_id, "Tâche": p.task_name,
                         "État": sim.state_of(p.task_id) if sim is not None else "",
                         "Avant : LLM": "—", "Après : LLM": p.model or "file d'attente",
                         "Avant : début (s)": None,
                         "Après : début (s)": None if p.start_s is None else round(p.start_s, 1),
                         "Δ énergie (Wh)": round(p.energy_wh, 4),
                         "Changement": "nouvelle planification"})
        return pd.DataFrame(rows)
    prev = {p.task_id: p for p in before.placements}
    rows = []
    for p in after.placements:
        q = prev.get(p.task_id)
        if q is None:
            change = "nouvelle tâche"
        elif q.deferred and not p.deferred:
            change = "sortie de la file d'attente"
        elif not q.deferred and p.deferred:
            change = "reportée"
        elif q.model != p.model:
            change = "changement de modèle"
        elif abs((q.start_s or 0) - (p.start_s or 0)) > 0.5:
            change = "décalée dans le temps"
        else:
            change = "inchangée"
        state = sim.state_of(p.task_id) if sim is not None else ""
        rows.append({
            "ID": p.task_id, "Tâche": p.task_name, "État": state,
            "Avant : LLM": "—" if q is None else (q.model or "file d'attente"),
            "Après : LLM": p.model or "file d'attente",
            "Avant : début (s)": None if q is None or q.start_s is None else round(q.start_s, 1),
            "Après : début (s)": None if p.start_s is None else round(p.start_s, 1),
            "Δ énergie (Wh)": round(p.energy_wh - (q.energy_wh if q else 0.0), 4),
            "Changement": change,
        })
    return pd.DataFrame(rows)
