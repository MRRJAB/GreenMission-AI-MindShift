"""Solution representation, metric computation and constraint auditing.

A :class:`Solution` is the single currency of this project: the MILP model, the
exhaustive search, the greedy heuristic and the "always powerful" baseline all
return one, so the evaluation harness can compare them on identical ground.

The :meth:`Solution.audit` method re-checks every constraint *from the problem
data*, independently of the solver that produced the solution.  A baseline that
violates the budget is therefore reported as violating it, instead of being
credited with a low consumption it had no right to.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .. import config as C
from .problem import ProblemData, Task


@dataclasses.dataclass
class TaskPlacement:
    task_id: str
    task_name: str
    task_type: str
    model: str | None            # None => deferred
    start_s: float | None
    end_s: float | None
    duration_s: float | None
    energy_wh: float
    carbon_g: float
    water_ml: float
    energy_mean_wh: float
    energy_std_wh: float
    capability: float | None
    capability_is_proxy: bool
    min_capability: float
    priority: str
    deadline_s: float | None
    deferred: bool
    estimation_method: str
    extrapolated: bool
    explanation: str = ""
    order: int | None = None

    @property
    def tardiness_s(self) -> float:
        if self.deferred or self.end_s is None or self.deadline_s is None:
            return 0.0
        return max(self.end_s - self.deadline_s, 0.0)


@dataclasses.dataclass
class ConstraintReport:
    satisfied: bool
    details: list[dict] = dataclasses.field(default_factory=list)

    def add(self, name: str, ok: bool, message: str, value=None, limit=None) -> None:
        self.details.append({"contrainte": name, "respectée": ok, "détail": message,
                             "valeur": value, "limite": limit})
        if not ok:
            self.satisfied = False

    def violations(self) -> list[dict]:
        return [d for d in self.details if not d["respectée"]]


@dataclasses.dataclass
class Solution:
    """A complete plan: who runs what, when, and what it costs."""

    method: str
    status: str                                   # OPTIMAL / FEASIBLE / INFEASIBLE / ...
    placements: list[TaskPlacement]
    objective_value: float | None = None
    solve_time_s: float = 0.0
    snapshot_date: str = ""
    policy_description: str = ""
    infeasibility_reasons: list[str] = dataclasses.field(default_factory=list)
    suggestions: list[str] = dataclasses.field(default_factory=list)
    solver_log: str = ""
    extra: dict = dataclasses.field(default_factory=dict)

    # ------------------------------------------------------------------ totals
    @property
    def feasible(self) -> bool:
        return self.status in ("OPTIMAL", "FEASIBLE")

    @property
    def executed(self) -> list[TaskPlacement]:
        return [p for p in self.placements if not p.deferred]

    @property
    def deferred(self) -> list[TaskPlacement]:
        return [p for p in self.placements if p.deferred]

    def total(self, metric: str) -> float:
        key = {"energy": "energy_wh", "carbon": "carbon_g", "water": "water_ml"}[metric]
        return float(sum(getattr(p, key) for p in self.executed))

    @property
    def total_energy_wh(self) -> float:
        return self.total("energy")

    @property
    def total_carbon_g(self) -> float:
        return self.total("carbon")

    @property
    def total_water_ml(self) -> float:
        return self.total("water")

    @property
    def makespan_s(self) -> float:
        ends = [p.end_s for p in self.executed if p.end_s is not None]
        return float(max(ends)) if ends else 0.0

    @property
    def total_busy_time_s(self) -> float:
        return float(sum(p.duration_s or 0.0 for p in self.executed))

    @property
    def mean_capability(self) -> float:
        caps = [p.capability for p in self.executed if p.capability is not None]
        return float(np.mean(caps)) if caps else float("nan")

    @property
    def weighted_mean_capability(self) -> float:
        from .problem import PRIORITY_LEVELS
        num = den = 0.0
        for p in self.executed:
            if p.capability is None:
                continue
            w = PRIORITY_LEVELS[p.priority]
            num += w * p.capability
            den += w
        return num / den if den else float("nan")

    @property
    def n_executed(self) -> int:
        return len(self.executed)

    @property
    def n_deferred(self) -> int:
        return len(self.deferred)

    @property
    def weighted_executed(self) -> int:
        from .problem import PRIORITY_LEVELS
        return int(sum(PRIORITY_LEVELS[p.priority] for p in self.executed))

    @property
    def total_tardiness_s(self) -> float:
        return float(sum(p.tardiness_s for p in self.placements))

    @property
    def n_proxy_capability(self) -> int:
        return sum(1 for p in self.executed if p.capability_is_proxy)

    @property
    def models_used(self) -> list[str]:
        return sorted({p.model for p in self.executed if p.model})

    # ------------------------------------------------------------------- audit
    def audit(self, problem: ProblemData) -> ConstraintReport:
        """Re-verify every constraint against the problem data."""
        rep = ConstraintReport(satisfied=True)

        # 1. single assignment
        seen: dict[str, int] = {}
        for p in self.placements:
            seen[p.task_id] = seen.get(p.task_id, 0) + 1
        dupes = [k for k, v in seen.items() if v > 1]
        missing = [t.task_id for t in problem.tasks if t.task_id not in seen]
        rep.add("Affectation unique", not dupes and not missing,
                "Chaque tâche apparaît exactement une fois."
                if not dupes and not missing else
                f"Doublons : {dupes}; manquantes : {missing}")

        by_id = {t.task_id: t for t in problem.tasks}

        # 2. capability threshold
        bad = [(p.task_id, p.capability, p.min_capability) for p in self.executed
               if p.capability is None or p.capability + 1e-9 < p.min_capability]
        rep.add("Seuil de capacité", not bad,
                "Toutes les tâches exécutées respectent leur seuil de capacité."
                if not bad else
                "; ".join(f"{t}: capacité {c} < seuil {m}" for t, c, m in bad))

        # 3. mandatory tasks never deferred
        bad_m = [p.task_id for p in self.deferred if not by_id[p.task_id].deferrable]
        rep.add("Tâches obligatoires exécutées", not bad_m,
                "Aucune tâche obligatoire n'a été reportée." if not bad_m
                else f"Tâches obligatoires reportées : {bad_m}")

        # 4. environmental budgets
        for metric in C.ENV_METRICS:
            lim = problem.budgets.limit(metric)
            if lim is None:
                continue
            used = self.total(metric) + problem.budgets.consumed(metric)
            ok = used <= lim + 1e-6
            rep.add(f"Budget {C.ENV_LABELS[metric].lower()}", ok,
                    f"{used:.3f} / {lim:.3f} {C.ENV_UNITS[metric]} "
                    f"(dont {problem.budgets.consumed(metric):.3f} déjà consommés)",
                    value=used, limit=lim)

        # 5. deadlines
        late = [(p.task_id, p.end_s, p.deadline_s) for p in self.executed
                if p.deadline_s is not None and p.end_s is not None
                and p.end_s > p.deadline_s + 1e-6]
        rep.add("Délais", not late,
                "Toutes les tâches exécutées respectent leur délai." if not late
                else "; ".join(f"{t}: fin {e:.1f}s > délai {d:.1f}s" for t, e, d in late))

        # 6. release times
        early = [(p.task_id, p.start_s, by_id[p.task_id].arrival_s) for p in self.executed
                 if p.start_s is not None and p.start_s + 1e-6 < by_id[p.task_id].arrival_s]
        rep.add("Dates d'arrivée", not early,
                "Aucune tâche ne démarre avant son arrivée." if not early
                else "; ".join(f"{t}: début {s:.1f}s < arrivée {a:.1f}s" for t, s, a in early))

        # 7. dependencies
        end_of = {p.task_id: p.end_s for p in self.executed}
        dep_bad: list[str] = []
        for p in self.executed:
            for dep in by_id[p.task_id].depends_on:
                if dep not in end_of:
                    dep_bad.append(f"{p.task_id} exécutée alors que {dep} ne l'est pas")
                elif p.start_s is not None and end_of[dep] is not None \
                        and p.start_s + 1e-6 < end_of[dep]:
                    dep_bad.append(
                        f"{p.task_id} démarre à {p.start_s:.1f}s avant la fin de "
                        f"{dep} ({end_of[dep]:.1f}s)")
        rep.add("Dépendances", not dep_bad,
                "Toutes les précédences sont respectées." if not dep_bad
                else "; ".join(dep_bad))

        # 8. concurrency
        events: list[tuple[float, int]] = []
        for s_, e_ in problem.reserved_intervals:
            events.append((s_, 1))
            events.append((e_, -1))
        for p in self.executed:
            if p.start_s is None or p.end_s is None:
                continue
            events.append((p.start_s, 1))
            events.append((p.end_s, -1))
        events.sort(key=lambda e: (e[0], -e[1] if e[1] < 0 else e[1]))
        cur = peak = 0
        for _, delta in sorted(events, key=lambda e: (e[0], e[1])):
            cur += delta
            peak = max(peak, cur)
        rep.add("Capacité d'exécution simultanée", peak <= problem.concurrency,
                f"Pic de {peak} tâche(s) en parallèle, limite {problem.concurrency}.",
                value=peak, limit=problem.concurrency)

        # 9. availability / compatibility of the chosen model
        bad_c: list[str] = []
        for p in self.executed:
            i = problem.task_index(p.task_id)
            try:
                j = problem.model_index(p.model)
            except KeyError:
                bad_c.append(f"{p.task_id}: modèle {p.model!r} hors catalogue")
                continue
            if not problem.compatible[i, j]:
                bad_c.append(f"{p.task_id} -> {p.model} : "
                             f"{problem.incompatibility_reason.get((i, j), 'incompatible')}")
        rep.add("Compatibilité / disponibilité des modèles", not bad_c,
                "Tous les couples (tâche, modèle) retenus sont compatibles." if not bad_c
                else "; ".join(bad_c))

        return rep

    # -------------------------------------------------------------- exporting
    def to_frame(self) -> pd.DataFrame:
        rows = []
        for p in sorted(self.placements, key=lambda q: (q.deferred, q.order if q.order is not None else 1e9)):
            rows.append({
                "Ordre": p.order,
                "ID": p.task_id,
                "Tâche": p.task_name,
                "Type": C.TASK_TYPES[p.task_type]["label"],
                "Statut": "Reportée" if p.deferred else "Exécutée",
                "LLM sélectionné": p.model or "—",
                "Début (s)": None if p.start_s is None else round(p.start_s, 1),
                "Fin (s)": None if p.end_s is None else round(p.end_s, 1),
                "Durée (s)": None if p.duration_s is None else round(p.duration_s, 1),
                "Énergie (Wh)": round(p.energy_wh, 4),
                "Carbone (gCO2e)": round(p.carbon_g, 4),
                "Eau (mL)": round(p.water_ml, 3),
                "σ énergie (Wh)": round(p.energy_std_wh, 4),
                "Capacité": None if p.capability is None else round(p.capability, 1),
                "Seuil": p.min_capability,
                "Capacité proxy": "oui" if p.capability_is_proxy else "non",
                "Priorité": p.priority,
                "Délai (s)": p.deadline_s,
                "Retard (s)": round(p.tardiness_s, 1),
                "Méthode d'estimation": p.estimation_method,
                "Hors intervalle": "oui" if p.extrapolated else "non",
                "Explication": p.explanation,
            })
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        return {
            "method": self.method,
            "status": self.status,
            "snapshot_date": self.snapshot_date,
            "objective_value": self.objective_value,
            "solve_time_s": round(self.solve_time_s, 4),
            "n_tasks": len(self.placements),
            "n_executed": self.n_executed,
            "n_deferred": self.n_deferred,
            "weighted_executed": self.weighted_executed,
            "total_energy_wh": self.total_energy_wh,
            "total_carbon_g": self.total_carbon_g,
            "total_water_ml": self.total_water_ml,
            "makespan_s": self.makespan_s,
            "total_busy_time_s": self.total_busy_time_s,
            "mean_capability": self.mean_capability,
            "weighted_mean_capability": self.weighted_mean_capability,
            "total_tardiness_s": self.total_tardiness_s,
            "n_proxy_capability": self.n_proxy_capability,
            "models_used": self.models_used,
        }


# --------------------------------------------------------------------------- #
# Placement helpers shared by all solvers
# --------------------------------------------------------------------------- #

def make_placement(
    problem: ProblemData,
    i: int,
    j: int | None,
    start_s: float | None = None,
    order: int | None = None,
    explanation: str = "",
) -> TaskPlacement:
    """Build a :class:`TaskPlacement` from problem data (single source of truth)."""
    t: Task = problem.tasks[i]
    if j is None:
        return TaskPlacement(
            task_id=t.task_id, task_name=t.name, task_type=t.task_type, model=None,
            start_s=None, end_s=None, duration_s=None,
            energy_wh=0.0, carbon_g=0.0, water_ml=0.0,
            energy_mean_wh=0.0, energy_std_wh=0.0,
            capability=None, capability_is_proxy=False,
            min_capability=t.min_capability, priority=t.priority,
            deadline_s=t.deadline_s, deferred=True,
            estimation_method="—", extrapolated=False,
            explanation=explanation or "Tâche reportée : placée en file d'attente.",
            order=order,
        )
    est = problem.estimates[(i, j)]
    tim = problem.time_estimates[(i, j)]
    score = problem.cap_scores[(i, j)]
    dur = float(problem.time_s[i, j])
    a = problem.metric_axis
    return TaskPlacement(
        task_id=t.task_id, task_name=t.name, task_type=t.task_type,
        model=problem.models[j].model,
        start_s=start_s, end_s=None if start_s is None else start_s + dur,
        duration_s=dur,
        energy_wh=float(problem.env[i, j, a("energy")]),
        carbon_g=float(problem.env[i, j, a("carbon")]),
        water_ml=float(problem.env[i, j, a("water")]),
        energy_mean_wh=float(problem.env_mean[i, j, a("energy")]),
        energy_std_wh=float(problem.env_std[i, j, a("energy")]),
        capability=score.score, capability_is_proxy=bool(score.is_proxy),
        min_capability=t.min_capability, priority=t.priority,
        deadline_s=t.deadline_s, deferred=False,
        estimation_method=est.method, extrapolated=bool(est.extrapolated),
        explanation=explanation, order=order,
    )


def explain_choice(problem: ProblemData, i: int, j: int) -> str:
    """Why this LLM for this task, in one sentence a jury can check."""
    t = problem.tasks[i]
    rec = problem.models[j]
    score = problem.cap_scores[(i, j)]
    e = problem.env[i, j, problem.metric_axis("energy")]
    dur = problem.time_s[i, j]
    js = problem.feasible_models(i)
    cheapest = min(js, key=lambda k: problem.env[i, k, problem.metric_axis("energy")])
    rank = sorted(js, key=lambda k: problem.env[i, k, problem.metric_axis("energy")]).index(j) + 1
    parts = [
        f"{rec.model} ({rec.company}, hôte {rec.host})",
        f"capacité {score.score:.1f}/100 sur {t.task_type} ≥ seuil {t.min_capability:.0f}"
        + (" [proxy]" if score.is_proxy else ""),
        f"{e:.3f} Wh estimés ({'le modèle le moins consommateur' if rank == 1 else str(rank) + 'ᵉ modèle le moins consommateur'} parmi "
        f"{len(js)} compatibles)",
        f"{dur:.1f} s estimés",
    ]
    if j != cheapest:
        cheap_name = problem.models[cheapest].model
        cheap_e = problem.env[i, cheapest, problem.metric_axis("energy")]
        parts.append(
            f"le modèle compatible le moins consommateur serait {cheap_name} "
            f"({cheap_e:.3f} Wh) ; il n'a pas été retenu car l'optimisation est "
            f"globale (budget, délais, dépendances, concurrence)"
        )
    return " ; ".join(parts) + "."
