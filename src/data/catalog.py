"""The LLM catalog: one record per model, built from a single snapshot.

A :class:`ModelRecord` holds everything the optimiser needs about one LLM:

* the **environmental grid** - the official per-request mean/std of energy,
  carbon and water at each output-length category present in the snapshot;
* the **performance grid** - time-to-first-token and throughput percentiles at
  each length category;
* the **infrastructure constants** of its host (power draw, PUE, WUE, CIF),
  which are what make the physical estimator in
  :mod:`src.mathematical_models.environment` possible;
* the **benchmark scores** used by the capability model.

Everything is read from the dataset.  No value is imputed, and a missing
measurement stays ``None``.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable

import numpy as np
import pandas as pd

from .. import config as C


@dataclasses.dataclass(frozen=True)
class EnvPoint:
    """Official environmental figures for one (model, output length) pair."""

    query_length: int
    energy_mean: float
    energy_std: float
    carbon_mean: float
    carbon_std: float
    water_mean: float
    water_std: float
    ttft: float
    tps: float
    ttft_percentiles: tuple[float, ...]
    tps_percentiles: tuple[float, ...]
    n_source_rows: int = 1

    def mean(self, metric: str) -> float:
        return {"energy": self.energy_mean, "carbon": self.carbon_mean,
                "water": self.water_mean}[metric]

    def std(self, metric: str) -> float:
        return {"energy": self.energy_std, "carbon": self.carbon_std,
                "water": self.water_std}[metric]


@dataclasses.dataclass(frozen=True)
class Infra:
    """Host infrastructure constants (identical for every model of a host)."""

    gpu_power_kw: float
    nongpu_power_kw: float
    gpu_util_max: float
    gpu_util_min: float
    nongpu_util: float
    pue: float
    wue_site: float
    wue_source: float
    cif: float

    @property
    def effective_power_kw(self) -> float:
        """Facility power of the *Combined* scenario (mean of Min and Max).

        The dataset's own ``Mean Combined`` columns are exactly the average of
        the Min and Max scenarios (verified to 1e-9 on the reference snapshot),
        so the Combined effective power uses the average GPU utilisation.
        """
        util = 0.5 * (self.gpu_util_max + self.gpu_util_min)
        return (self.gpu_power_kw * util + self.nongpu_power_kw * self.nongpu_util) * self.pue

    def power_kw(self, scenario: str = "combined") -> float:
        util = {"max": self.gpu_util_max, "min": self.gpu_util_min,
                "combined": 0.5 * (self.gpu_util_max + self.gpu_util_min)}[scenario]
        return (self.gpu_power_kw * util + self.nongpu_power_kw * self.nongpu_util) * self.pue


@dataclasses.dataclass(frozen=True)
class ModelRecord:
    """One LLM as the optimiser sees it."""

    model: str
    api_id: str
    company: str
    size: str
    hardware: str
    host: str
    context_window_text: str
    context_window_tokens: float
    snapshot_date: pd.Timestamp
    infra: Infra
    env_points: tuple[EnvPoint, ...]
    benchmarks: dict[str, float]

    # ---------------------------------------------------------------- helpers
    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(p.query_length for p in self.env_points)

    @property
    def length_range(self) -> tuple[int, int]:
        ls = self.lengths
        return (min(ls), max(ls))

    def point(self, query_length: int) -> EnvPoint | None:
        for p in self.env_points:
            if p.query_length == query_length:
                return p
        return None

    def benchmark(self, name: str) -> float | None:
        v = self.benchmarks.get(name)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return float(v)

    @property
    def general_index(self) -> float | None:
        return self.benchmark(C.GENERAL_CAPABILITY_COLUMN)


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #

def _f(row: pd.Series, col: str) -> float:
    v = row.get(col, np.nan)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v


def build_catalog(
    snapshot: pd.DataFrame,
    require_complete_env: bool = True,
) -> tuple[list[ModelRecord], pd.DataFrame]:
    """Build the catalog from one snapshot.

    Parameters
    ----------
    snapshot
        Rows of a single ``SnapshotDate`` (see :func:`src.data.loader.get_snapshot`).
    require_complete_env
        Keep only models having at least one output-length category with a
        complete environmental + performance record.  Models dropped this way
        are listed in the returned quality table, never silently discarded.

    Returns
    -------
    (records, quality_table)
        ``quality_table`` has one row per model of the snapshot and documents
        how many length categories it had, which benchmarks were missing and
        why it was dropped if it was.
    """
    dates = snapshot[C.COL_DATE].unique()
    if len(dates) != 1:
        raise ValueError(
            f"build_catalog attend un seul snapshot, {len(dates)} dates reçues. "
            "Mélanger des dates fausserait les comparaisons."
        )
    snapshot_date = pd.Timestamp(dates[0])

    required = [C.COL_ENERGY_MEAN, C.COL_CARBON_MEAN, C.COL_WATER_MEAN,
                C.COL_ENERGY_STD, C.COL_TTFT, C.COL_TPS]

    records: list[ModelRecord] = []
    quality_rows: list[dict] = []

    for model, g in snapshot.groupby(C.COL_MODEL, sort=True):
        g = g.sort_values(C.COL_QUERY_LENGTH)
        first = g.iloc[0]

        points: list[EnvPoint] = []
        for _, row in g.iterrows():
            if require_complete_env and not all(np.isfinite(_f(row, c)) for c in required):
                continue
            tps = _f(row, C.COL_TPS)
            if require_complete_env and (not np.isfinite(tps) or tps <= 0):
                continue
            points.append(EnvPoint(
                query_length=int(row[C.COL_QUERY_LENGTH]),
                energy_mean=_f(row, C.COL_ENERGY_MEAN),
                energy_std=_f(row, C.COL_ENERGY_STD),
                carbon_mean=_f(row, C.COL_CARBON_MEAN),
                carbon_std=_f(row, C.COL_CARBON_STD),
                water_mean=_f(row, C.COL_WATER_MEAN),
                water_std=_f(row, C.COL_WATER_STD),
                ttft=_f(row, C.COL_TTFT),
                tps=tps,
                ttft_percentiles=tuple(_f(row, c) for c in C.TTFT_PERCENTILE_COLUMNS),
                tps_percentiles=tuple(_f(row, c) for c in C.TPS_PERCENTILE_COLUMNS),
                n_source_rows=int(row.get("n_source_rows", 1) or 1),
            ))

        benchmarks = {c: _f(first, c) for c in C.BENCHMARK_COLUMNS if c in g.columns}
        # Benchmarks are model-level, not length-level: take the first non-null
        # value across the model's rows of this snapshot.
        for c in list(benchmarks):
            if not np.isfinite(benchmarks[c]):
                series = pd.to_numeric(g[c], errors="coerce").dropna()
                benchmarks[c] = float(series.iloc[0]) if len(series) else float("nan")
        missing_benchmarks = [c for c, v in benchmarks.items() if not np.isfinite(v)]

        reason = ""
        if not points:
            reason = "aucune catégorie de longueur avec un enregistrement complet"

        quality_rows.append({
            "Model": model,
            "Company": first[C.COL_COMPANY],
            "Host": first[C.COL_HOST],
            "Hardware": first[C.COL_HARDWARE],
            "n_length_categories": len(points),
            "lengths": tuple(p.query_length for p in points),
            "n_benchmarks_present": len(benchmarks) - len(missing_benchmarks),
            "n_benchmarks_missing": len(missing_benchmarks),
            "missing_benchmarks": tuple(missing_benchmarks),
            "kept": bool(points),
            "drop_reason": reason,
        })
        if not points:
            continue

        infra = Infra(
            gpu_power_kw=_f(first, C.COL_GPU_POWER),
            nongpu_power_kw=_f(first, C.COL_NONGPU_POWER),
            gpu_util_max=_f(first, C.COL_GPU_UTIL_MAX),
            gpu_util_min=_f(first, C.COL_GPU_UTIL_MIN),
            nongpu_util=_f(first, C.COL_NONGPU_UTIL),
            pue=_f(first, C.COL_PUE),
            wue_site=_f(first, C.COL_WUE_SITE),
            wue_source=_f(first, C.COL_WUE_SOURCE),
            cif=_f(first, C.COL_CIF),
        )

        records.append(ModelRecord(
            model=str(model),
            api_id=str(first[C.COL_API_ID]),
            company=str(first[C.COL_COMPANY]),
            size=str(first[C.COL_SIZE]),
            hardware=str(first[C.COL_HARDWARE]),
            host=str(first[C.COL_HOST]),
            context_window_text=str(first[C.COL_CONTEXT_WINDOW]),
            context_window_tokens=_f(first, "ContextWindowTokens"),
            snapshot_date=snapshot_date,
            infra=infra,
            env_points=tuple(points),
            benchmarks=benchmarks,
        ))

    return records, pd.DataFrame(quality_rows)


def catalog_to_frame(records: Iterable[ModelRecord]) -> pd.DataFrame:
    """Flat, display-friendly view of the catalog (one row per model)."""
    rows = []
    for r in records:
        row = {
            "Model": r.model,
            "API ID": r.api_id,
            "Company": r.company,
            "Size": r.size,
            "Host": r.host,
            "Hardware": r.hardware,
            "ContextWindow": r.context_window_text,
            "ContextWindowTokens": r.context_window_tokens,
            "Lengths": ", ".join(str(x) for x in r.lengths),
            "PUE": r.infra.pue,
            "CIF (kgCO2e/kWh)": r.infra.cif,
            "WUE Site (L/kWh)": r.infra.wue_site,
            "WUE Source (L/kWh)": r.infra.wue_source,
            "Puissance effective (kW)": round(r.infra.effective_power_kw, 4),
        }
        base = r.point(min(r.lengths))
        row["Énergie @%d tok (Wh)" % base.query_length] = base.energy_mean
        row["Carbone @%d tok (gCO2e)" % base.query_length] = base.carbon_mean
        row["Eau @%d tok (mL)" % base.query_length] = base.water_mean
        row["TTFT (s)"] = base.ttft
        row["Tokens/s"] = base.tps
        for b in C.BENCHMARK_COLUMNS:
            v = r.benchmark(b)
            row[b] = v
        rows.append(row)
    return pd.DataFrame(rows)
