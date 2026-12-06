"""Problem definition: tasks, constraints, objectives, and the precomputed cost tables.

This module turns a workflow (a list of :class:`Task`) plus a catalog of LLMs
into the numeric tables the solvers consume:

* ``env[i][j][metric]`` - planning value of the footprint of task *i* on model *j*
  (nominal mean, or ``mu + k*sigma`` in robust mode);
* ``time[i][j]`` - estimated execution time in seconds;
* ``cap[i][j]`` - capability score, and the **compatibility** mask that encodes
  the minimum-capability, context-window and availability constraints.

Building these tables once keeps the solvers pure integer programs and makes the
exhaustive search, the greedy baseline and the MILP model share *exactly* the
same data - a prerequisite for a fair comparison.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .. import config as C
from ..data.catalog import ModelRecord
from ..mathematical_models import capability as cap_mod
from ..mathematical_models import environment as env_mod
from ..mathematical_models import timing as time_mod
from ..mathematical_models.uncertainty import NOMINAL, UncertaintyPolicy

#: Priority weights.  Each level is worth three times the level below, so that
#: when the budget forces deferrals, two "normal" tasks are never sacrificed to
#: keep two "low" ones (a linear 1-2-3-4 scale would make those choices tie).
PRIORITY_LEVELS = {"critical": 27, "high": 9, "normal": 3, "low": 1}


@dataclasses.dataclass
class Task:
    """One unit of work to be assigned to an LLM.

    Attributes
    ----------
    task_id, name, task_type
        Identity and family (``task_type`` must be a key of ``config.TASK_TYPES``).
    output_tokens
        Estimated number of **generated output** tokens - the quantity the
        dataset's ``Query Length`` measures.  Supplied by the user; it is an
        estimate, never a measurement (see docs/LIMITATIONS.md).
    min_capability
        Minimum capability score (0-100) required on the task family's
        benchmarks.
    priority
        ``critical`` / ``high`` / ``normal`` / ``low``.  Used as the weight of
        the task in "maximise weighted executed tasks" and in the deferral
        penalty.
    arrival_s, deadline_s
        Release time and absolute deadline, in seconds from the start of the
        planning window.  ``deadline_s=None`` means no deadline.
    deferrable
        If ``False`` the task is **mandatory**: the solver may never defer it,
        and an instance where it cannot be placed is reported infeasible rather
        than silently dropping it.
    depends_on
        Ids of tasks that must *finish* before this one may start.
    min_context_tokens
        Minimum context window required of the model, in tokens.
    """

    task_id: str
    name: str
    task_type: str
    output_tokens: int
    min_capability: float = 0.0
    priority: str = "normal"
    arrival_s: float = 0.0
    deadline_s: float | None = None
    deferrable: bool = True
    depends_on: tuple[str, ...] = ()
    min_context_tokens: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        if self.task_type not in C.TASK_TYPES:
            raise ValueError(
                f"Tâche {self.task_id}: type {self.task_type!r} inconnu. "
                f"Types valides : {sorted(C.TASK_TYPES)}"
            )
        if self.priority not in PRIORITY_LEVELS:
            raise ValueError(
                f"Tâche {self.task_id}: priorité {self.priority!r} invalide. "
                f"Valeurs valides : {sorted(PRIORITY_LEVELS)}"
            )
        if self.output_tokens <= 0:
            raise ValueError(f"Tâche {self.task_id}: output_tokens doit être > 0.")
        if not 0.0 <= self.min_capability <= 100.0:
            raise ValueError(f"Tâche {self.task_id}: min_capability doit être dans [0, 100].")
        if self.deadline_s is not None and self.deadline_s <= self.arrival_s:
            raise ValueError(
                f"Tâche {self.task_id}: deadline ({self.deadline_s}) doit être "
                f"postérieure à l'arrivée ({self.arrival_s})."
            )
        self.depends_on = tuple(self.depends_on)

    @property
    def weight(self) -> int:
        return PRIORITY_LEVELS[self.priority]

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["depends_on"] = list(self.depends_on)
        return d


@dataclasses.dataclass
class Budgets:
    """Environmental budgets for the whole planning window.

    ``None`` means "no budget on this metric".  ``consumed`` lets the dynamic
    simulator deduct what already-executed tasks have spent.
    """

    energy_wh: float | None = None
    carbon_g: float | None = None
    water_ml: float | None = None
    consumed_energy_wh: float = 0.0
    consumed_carbon_g: float = 0.0
    consumed_water_ml: float = 0.0

    def limit(self, metric: str) -> float | None:
        return {"energy": self.energy_wh, "carbon": self.carbon_g,
                "water": self.water_ml}[metric]

    def consumed(self, metric: str) -> float:
        return {"energy": self.consumed_energy_wh, "carbon": self.consumed_carbon_g,
                "water": self.consumed_water_ml}[metric]

    def remaining(self, metric: str) -> float | None:
        lim = self.limit(metric)
        if lim is None:
            return None
        return max(lim - self.consumed(metric), 0.0)

    def active_metrics(self) -> tuple[str, ...]:
        return tuple(m for m in C.ENV_METRICS if self.limit(m) is not None)


OBJECTIVES = {
    "min_energy": "Minimiser l'énergie totale (Wh)",
    "min_carbon": "Minimiser le carbone total (gCO2e)",
    "min_water": "Minimiser l'eau totale (mL)",
    "min_makespan": "Minimiser le temps total d'exécution (s)",
    "max_capability": "Maximiser la capacité moyenne pondérée",
    "max_executed": "Maximiser le nombre pondéré de tâches exécutées",
    "weighted": "Somme pondérée d'indicateurs normalisés",
}


@dataclasses.dataclass
class ObjectiveSpec:
    r"""What to optimise, and how to combine incommensurable units.

    Wh, gCO2e, mL and seconds are **never** summed directly.  Each criterion is
    first normalised to [0, 1] by its own range over the *feasible assignments
    of this instance*:

    .. math:: \tilde c = \frac{c - c_\min}{c_\max - c_\min}

    where :math:`c_\min`/:math:`c_\max` are the best and worst achievable totals
    obtained by assigning every task to its individually best / worst compatible
    model.  The weighted objective is then :math:`\sum_k w_k \tilde c_k` with
    :math:`\sum_k w_k = 1` - a dimensionless quantity.

    ``mode`` selects the formulation:

    * ``"single"``   - one criterion, the others only as constraints;
    * ``"weighted"`` - normalised weighted sum;
    * ``"lexicographic"`` - optimise ``priority_order`` one criterion at a time,
      freezing each optimum (within ``lex_tolerance``) before the next.
    """

    mode: str = "single"
    primary: str = "min_energy"
    weights: dict[str, float] = dataclasses.field(default_factory=dict)
    priority_order: tuple[str, ...] = ()
    lex_tolerance: float = 0.01
    deferral_penalty: float = 0.30
    tardiness_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("single", "weighted", "lexicographic"):
            raise ValueError(f"mode d'objectif invalide : {self.mode!r}")
        if self.mode == "single" and self.primary not in OBJECTIVES:
            raise ValueError(f"objectif inconnu : {self.primary!r}")
        if self.mode == "weighted":
            if not self.weights:
                raise ValueError("mode 'weighted' exige des poids.")
            bad = [k for k in self.weights if k not in OBJECTIVES]
            if bad:
                raise ValueError(f"objectifs inconnus dans weights : {bad}")
            total = sum(self.weights.values())
            if total <= 0:
                raise ValueError("la somme des poids doit être > 0.")
            self.weights = {k: v / total for k, v in self.weights.items()}
        if self.mode == "lexicographic" and not self.priority_order:
            raise ValueError("mode 'lexicographic' exige priority_order.")


@dataclasses.dataclass
class ProblemData:
    """Everything the solvers need, with the incompatibilities already resolved."""

    tasks: list[Task]
    models: list[ModelRecord]
    env: np.ndarray                 # (n_tasks, n_models, 3) planning footprint
    env_mean: np.ndarray            # (n_tasks, n_models, 3) nominal mean
    env_std: np.ndarray             # (n_tasks, n_models, 3) published sigma
    time_s: np.ndarray              # (n_tasks, n_models)
    cap: np.ndarray                 # (n_tasks, n_models) capability score
    compatible: np.ndarray          # (n_tasks, n_models) bool
    cap_is_proxy: np.ndarray        # (n_tasks, n_models) bool
    estimates: dict                 # (i, j) -> EnvEstimate, for explanations
    time_estimates: dict            # (i, j) -> TimeEstimate
    cap_scores: dict                # (i, j) -> CapabilityScore
    incompatibility_reason: dict    # (i, j) -> str
    budgets: Budgets
    policy: UncertaintyPolicy
    snapshot_date: str
    concurrency: int = C.DEFAULT_CONCURRENCY
    horizon_s: float | None = None
    #: Execution slots already occupied by tasks running when the plan is
    #: (re)computed, as absolute (start_s, end_s) intervals.  They are not
    #: decision variables: the dynamic simulator never touches a running task.
    reserved_intervals: list = dataclasses.field(default_factory=list)
    blocked_models: frozenset = frozenset()

    def reserved_at(self, t: float) -> int:
        return sum(1 for s, e in self.reserved_intervals if s <= t < e)

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_models(self) -> int:
        return len(self.models)

    def model_index(self, name: str) -> int:
        for j, m in enumerate(self.models):
            if m.model == name:
                return j
        raise KeyError(name)

    def task_index(self, task_id: str) -> int:
        for i, t in enumerate(self.tasks):
            if t.task_id == task_id:
                return i
        raise KeyError(task_id)

    def metric_axis(self, metric: str) -> int:
        return C.ENV_METRICS.index(metric)

    def feasible_models(self, i: int) -> list[int]:
        return [j for j in range(self.n_models) if self.compatible[i, j]]

    # -------------------------------------------------------------- diagnostics
    def diagnose(self) -> list[str]:
        """Human-readable reasons an instance may be infeasible."""
        msgs: list[str] = []
        for i, t in enumerate(self.tasks):
            if not self.feasible_models(i):
                reasons = {self.incompatibility_reason.get((i, j), "?")
                           for j in range(self.n_models)}
                msgs.append(
                    f"Tâche « {t.name} » ({t.task_id}) : aucun modèle compatible. "
                    f"Causes rencontrées : {'; '.join(sorted(reasons))}."
                )
            elif t.deadline_s is not None:
                best = min(self.time_s[i, j] for j in self.feasible_models(i))
                if t.arrival_s + best > t.deadline_s:
                    msgs.append(
                        f"Tâche « {t.name} » : même le modèle le plus rapide "
                        f"({best:.1f} s estimé) dépasse le délai "
                        f"({t.deadline_s - t.arrival_s:.1f} s disponibles)."
                    )
        for metric in self.budgets.active_metrics():
            axis = self.metric_axis(metric)
            total_min = 0.0
            ok = True
            for i, t in enumerate(self.tasks):
                js = self.feasible_models(i)
                if not js:
                    ok = False
                    break
                if not t.deferrable:
                    total_min += min(self.env[i, j, axis] for j in js)
            rem = self.budgets.remaining(metric)
            if ok and rem is not None and total_min > rem + 1e-9:
                msgs.append(
                    f"Budget {C.ENV_LABELS[metric].lower()} insuffisant : les tâches "
                    f"obligatoires coûtent au minimum {total_min:.2f} "
                    f"{C.ENV_UNITS[metric]}, budget restant {rem:.2f} "
                    f"{C.ENV_UNITS[metric]}."
                )
        # dependency sanity
        ids = {t.task_id for t in self.tasks}
        for t in self.tasks:
            for dep in t.depends_on:
                if dep not in ids:
                    msgs.append(f"Tâche « {t.name} » dépend de {dep!r}, absent du workflow.")
        if _has_cycle(self.tasks):
            msgs.append("Les dépendances entre tâches contiennent un cycle.")
        return msgs


def _has_cycle(tasks: Sequence[Task]) -> bool:
    graph = {t.task_id: list(t.depends_on) for t in tasks}
    state: dict[str, int] = {}

    def visit(n: str) -> bool:
        if state.get(n) == 1:
            return True
        if state.get(n) == 2:
            return False
        state[n] = 1
        for m in graph.get(n, ()):
            if m in graph and visit(m):
                return True
        state[n] = 2
        return False

    return any(visit(n) for n in graph)


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #

def build_problem(
    tasks: Sequence[Task],
    models: Sequence[ModelRecord],
    budgets: Budgets | None = None,
    policy: UncertaintyPolicy | None = None,
    unavailable_models: Iterable[str] = (),
    estimation_method: str = "physical",
    concurrency: int = C.DEFAULT_CONCURRENCY,
    horizon_s: float | None = None,
    reserved_intervals: Sequence[tuple[float, float]] = (),
    allow_extrapolation: bool = False,
) -> ProblemData:
    """Precompute every cost table, and the compatibility mask with its reasons.

    A model whose published lengths do not bracket a task's ``output_tokens``
    is **not compatible** with that task (reason recorded), because its cost
    would otherwise be read off the nearest published length - a silent
    under- or over-estimate.  ``allow_extrapolation=True`` lifts the rule; the
    placements are then flagged ``extrapolated``.
    """
    tasks = list(tasks)
    models = list(models)
    if not tasks:
        raise ValueError("Le workflow ne contient aucune tâche.")
    if not models:
        raise ValueError("Le catalogue de modèles est vide.")
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != len(ids):
        dup = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"Identifiants de tâches dupliqués : {dup}")

    policy = policy or NOMINAL
    budgets = budgets or Budgets()
    blocked = {str(m) for m in unavailable_models}

    n, m = len(tasks), len(models)
    env = np.zeros((n, m, 3))
    env_mean = np.zeros((n, m, 3))
    env_std = np.zeros((n, m, 3))
    time_s = np.full((n, m), np.inf)
    cap = np.full((n, m), np.nan)
    compatible = np.zeros((n, m), dtype=bool)
    cap_is_proxy = np.zeros((n, m), dtype=bool)
    estimates: dict = {}
    time_estimates: dict = {}
    cap_scores: dict = {}
    reasons: dict = {}

    snapshot = str(models[0].snapshot_date.date())

    for i, t in enumerate(tasks):
        for j, rec in enumerate(models):
            score = cap_mod.score_model(rec, t.task_type)
            cap_scores[(i, j)] = score
            cap[i, j] = score.score if score.available else np.nan
            cap_is_proxy[i, j] = score.is_proxy

            est = env_mod.estimate(rec, t.output_tokens, method=estimation_method)
            estimates[(i, j)] = est
            tim = time_mod.estimate_time(
                rec, t.output_tokens, percentile=policy.effective_latency_percentile
            )
            time_estimates[(i, j)] = tim

            for a, metric in enumerate(C.ENV_METRICS):
                env_mean[i, j, a] = est.mean(metric)
                env_std[i, j, a] = est.std(metric)
                env[i, j, a] = policy.value(est.mean(metric), est.std(metric))
            time_s[i, j] = tim.seconds

            # ---- compatibility -------------------------------------------
            if rec.model in blocked:
                reasons[(i, j)] = "modèle marqué indisponible"
                continue
            if not score.available:
                reasons[(i, j)] = "aucun score de capacité disponible"
                continue
            if est.extrapolated and not allow_extrapolation:
                lo_x, hi_x = rec.length_range
                reasons[(i, j)] = (f"{t.output_tokens} tokens hors de l'intervalle publié "
                                   f"[{lo_x}, {hi_x}] pour ce modèle : pas d'extrapolation")
                continue
            if score.score < t.min_capability:
                reasons[(i, j)] = (f"capacité {score.score:.1f} < seuil requis "
                                   f"{t.min_capability:.1f}")
                continue
            if t.min_context_tokens > 0:
                ctx = rec.context_window_tokens
                if not np.isfinite(ctx):
                    reasons[(i, j)] = "fenêtre de contexte inconnue"
                    continue
                if ctx < t.min_context_tokens:
                    reasons[(i, j)] = (f"fenêtre de contexte {ctx:.0f} < "
                                       f"{t.min_context_tokens:.0f} tokens requis")
                    continue
            if not np.isfinite(time_s[i, j]) or not np.isfinite(env[i, j, 0]):
                reasons[(i, j)] = "estimation environnementale ou temporelle indisponible"
                continue
            if t.deadline_s is not None and t.arrival_s + time_s[i, j] > t.deadline_s + 1e-9:
                reasons[(i, j)] = (f"temps estimé {time_s[i, j]:.1f} s incompatible avec "
                                   f"le délai de {t.deadline_s - t.arrival_s:.1f} s")
                continue
            compatible[i, j] = True
            reasons[(i, j)] = "compatible"

    return ProblemData(
        tasks=tasks, models=models, env=env, env_mean=env_mean, env_std=env_std,
        time_s=time_s, cap=cap, compatible=compatible, cap_is_proxy=cap_is_proxy,
        estimates=estimates, time_estimates=time_estimates, cap_scores=cap_scores,
        incompatibility_reason=reasons, budgets=budgets, policy=policy,
        snapshot_date=snapshot, concurrency=max(1, int(concurrency)), horizon_s=horizon_s,
        reserved_intervals=[(float(a), float(b)) for a, b in reserved_intervals],
        blocked_models=frozenset(blocked),
    )


# --------------------------------------------------------------------------- #
# Workflow (de)serialisation
# --------------------------------------------------------------------------- #

def tasks_to_json(tasks: Sequence[Task], path: str | Path | None = None) -> str:
    payload = json.dumps([t.as_dict() for t in tasks], indent=2, ensure_ascii=False)
    if path is not None:
        Path(path).write_text(payload, encoding="utf-8")
    return payload


def tasks_from_json(data: str | bytes | Path) -> list[Task]:
    if isinstance(data, Path):
        data = data.read_text(encoding="utf-8")
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    raw = json.loads(data)
    if isinstance(raw, dict):
        raw = raw.get("tasks", [])
    return [Task(**{k: v for k, v in item.items() if k in {f.name for f in dataclasses.fields(Task)}})
            for item in raw]


def tasks_from_records(records: Iterable[dict]) -> list[Task]:
    """Build tasks from CSV-like dict rows (used by the CSV import in the UI)."""
    fields = {f.name for f in dataclasses.fields(Task)}
    out: list[Task] = []
    for r in records:
        kw: dict = {}
        for k, v in r.items():
            key = str(k).strip()
            if key not in fields:
                continue
            if v is None or (isinstance(v, str) and not v.strip()):
                continue
            if key in ("output_tokens",):
                kw[key] = int(float(v))
            elif key in ("min_capability", "arrival_s", "deadline_s", "min_context_tokens"):
                kw[key] = float(v)
            elif key == "deferrable":
                kw[key] = str(v).strip().lower() in ("1", "true", "yes", "oui", "vrai")
            elif key == "depends_on":
                kw[key] = tuple(x.strip() for x in str(v).split(";") if x.strip())
            else:
                kw[key] = str(v)
        out.append(Task(**kw))
    return out
