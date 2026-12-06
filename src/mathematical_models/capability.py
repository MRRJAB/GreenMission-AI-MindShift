"""Capability model: how well is an LLM suited to a task family?

The score for a (model, task type) pair is a weighted average of the
**specialised benchmarks** the dataset actually publishes for that family:

.. math:: \\mathrm{cap}(j, \\tau) = \\frac{\\sum_{b \\in B_\\tau} w_b \\, s_{j,b}}
                                        {\\sum_{b \\in B_\\tau} w_b}

restricted to the benchmarks :math:`b` for which model :math:`j` has a value.
Scores are the published percentages (0-100), so a threshold of 60 reads as
"at least 60 % average on the relevant benchmarks".

Three honesty rules are enforced in code:

1. **A benchmark score is not a success probability.** The returned object is
   named a *capability score*; nothing in the codebase converts it to a
   probability of answering a given request correctly.
2. **Proxies are declared.** The dataset has no translation benchmark and no
   administrative-writing benchmark.  Those task families are mapped to related
   benchmarks and the result carries ``is_proxy=True``; the UI prints
   "proxy" next to the score.  When a model has *no* specialised benchmark for
   the family, the general ``Artificial Analysis Intelligence Index`` is used,
   again with ``is_proxy=True`` and a coverage of 0.
3. **No invented scores.** If neither a specialised benchmark nor the general
   index is available, the score is ``None`` and the model is simply not
   eligible for that task family.  It is never replaced by zero or by a mean.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .. import config as C
from ..data.catalog import ModelRecord


@dataclasses.dataclass(frozen=True)
class CapabilityScore:
    model: str
    task_type: str
    score: float | None
    is_proxy: bool
    coverage: float            # fraction of the family's benchmark weight available
    used_benchmarks: tuple[str, ...]
    missing_benchmarks: tuple[str, ...]
    note: str = ""

    @property
    def available(self) -> bool:
        return self.score is not None and np.isfinite(self.score)


def score_model(record: ModelRecord, task_type: str,
                min_coverage: float = C.DEFAULT_MIN_COVERAGE) -> CapabilityScore:
    """Capability score of ``record`` for ``task_type`` (0-100), or ``None``.

    A specialised score is only trusted when the benchmarks the model actually
    has cover at least ``min_coverage`` of the family's weight; below that the
    model is declared not eligible for the family, with the reason.
    """
    if task_type not in C.TASK_TYPES:
        raise KeyError(
            f"Type de tâche inconnu : {task_type!r}. "
            f"Types disponibles : {sorted(C.TASK_TYPES)}"
        )
    spec = C.TASK_TYPES[task_type]
    weights: dict[str, float] = spec["benchmarks"]

    used: list[str] = []
    missing: list[str] = []
    num = 0.0
    den = 0.0
    total_weight = sum(weights.values()) or 0.0

    for bench, w in weights.items():
        v = record.benchmark(bench)
        if v is None or bench in C.NON_PERCENT_BENCHMARKS:
            missing.append(bench)
            continue
        used.append(bench)
        num += w * float(np.clip(v, 0.0, 100.0))
        den += w

    if den > 0 and total_weight and den / total_weight + 1e-12 < min_coverage:
        coverage = den / total_weight
        return CapabilityScore(
            record.model, task_type, None, bool(spec["proxy_only"]), float(coverage),
            tuple(used), tuple(missing),
            f"Couverture insuffisante des benchmarks de la famille ({coverage:.0%} "
            f"< {min_coverage:.0%} requis ; manquants : {', '.join(missing)}). "
            "Une moyenne sur les seuls benchmarks présents serait biaisée : le "
            "modèle n'est pas déclaré éligible (aucun score inventé).",
        )

    if den > 0:
        score = num / den
        coverage = den / total_weight if total_weight else 1.0
        is_proxy = bool(spec["proxy_only"])
        note = (
            "Score composé des benchmarks spécialisés disponibles."
            if coverage >= 0.999 else
            f"Couverture partielle des benchmarks ({coverage:.0%}) : "
            f"manquants = {', '.join(missing)}."
        )
        if is_proxy:
            note = ("Aucun benchmark dédié à cette famille dans le dataset ; "
                    "score construit sur des benchmarks apparentés (proxy). ") + note
        return CapabilityScore(record.model, task_type, float(score), is_proxy,
                               float(coverage), tuple(used), tuple(missing), note)

    # Fallback on the general intelligence index, explicitly flagged.
    general = record.general_index
    if general is not None and np.isfinite(general):
        return CapabilityScore(
            record.model, task_type, float(np.clip(general, 0.0, 100.0)), True, 0.0,
            (C.GENERAL_CAPABILITY_COLUMN,), tuple(weights),
            "Aucun benchmark spécialisé disponible pour ce modèle : repli sur "
            "l'indice d'intelligence général, utilisé comme PROXY.",
        )

    return CapabilityScore(
        record.model, task_type, None, True, 0.0, (), tuple(weights),
        "Ni benchmark spécialisé ni indice général disponible : le modèle n'est "
        "pas éligible à cette famille de tâches (aucun score inventé).",
    )


def capability_matrix(records: list[ModelRecord], task_types: list[str]) -> dict:
    """``{(model, task_type): CapabilityScore}`` for all requested pairs."""
    return {(r.model, t): score_model(r, t) for r in records for t in task_types}


def mapping_table() -> list[dict]:
    """Human-readable table of the task-type -> benchmark mapping (for the docs/UI)."""
    rows = []
    for key, spec in C.TASK_TYPES.items():
        rows.append({
            "task_type": key,
            "label": spec["label"],
            "benchmarks": ", ".join(f"{b} ({w:.0%})" for b, w in spec["benchmarks"].items())
                          or "— (indice général uniquement)",
            "proxy": "oui" if spec["proxy_only"] else "non",
        })
    return rows


def benchmark_availability(records: list[ModelRecord]) -> list[dict]:
    """Coverage of every benchmark over the catalog, used by the UI and the docs."""
    rows = []
    n = len(records) or 1
    for bench in C.BENCHMARK_COLUMNS:
        present = sum(1 for r in records if r.benchmark(bench) is not None)
        rows.append({
            "benchmark": bench,
            "models_with_value": present,
            "models_total": len(records),
            "coverage": present / n,
            "scale": "index (peut être négatif)" if bench in C.NON_PERCENT_BENCHMARKS
                     else ("index 0-100" if bench == C.COL_AA_INDEX else "pourcentage 0-100"),
        })
    return rows
