r"""Environmental estimation for an arbitrary output length.

Three estimators, all built on the official dataset values.

**1. Exact (``"exact"``)** - when the requested output length is one of the
snapshot's official categories, the dataset value is returned unchanged. This
is always preferred and is what the optimiser uses in the demo scenarios.

**2. Piecewise-linear (``"linear"``)** - the interpolation prescribed by the
brief.  For :math:`x_1 \le x \le x_2` two consecutive official categories,

.. math:: E(x) = E_1 + \frac{x - x_1}{x_2 - x_1}\,(E_2 - E_1)

applied independently to energy, carbon and water.

**3. Physical (``"physical"``, the default for intermediate lengths)** - built
from the dataset's *own* infrastructure columns.  Section A.4 of the cahier des
charges gives GPU/non-GPU power draw, utilisation rates, PUE, WUE and CIF, and
the per-request impact columns turn out to be exactly reproducible from them:

.. math::

   E(x) \;=\; P_\text{eff}\;\cdot\;
     \frac{1}{5}\sum_{i=1}^{5}\!\Big(f_i + \frac{x}{v_i}\Big) \cdot \frac{1000}{3600}

where :math:`P_\text{eff} = (P_\text{GPU} u_\text{GPU} + P_\text{nonGPU}
u_\text{nonGPU})\,\mathrm{PUE}` in kW, and :math:`(f_i, v_i)` are the five
published percentiles of time-to-first-token and throughput.  On the reference
snapshot this reproduces ``Mean Max Energy (Wh)`` with a median ratio of 1.018
(5th percentile 1.000, 95th percentile 1.086) - see
``experiments/exp01_model_validation.py``.  :math:`f_i` and :math:`v_i` are
themselves interpolated linearly in :math:`x` between the official categories,
and a multiplicative calibration factor forces the estimator to reproduce the
published value exactly at the surrounding categories.

Derived quantities are **not** interpolated independently; they are derived from
energy through relations verified exactly (to 1e-8 relative) on the dataset:

.. math::

   \text{carbon [gCO2e]} = E\,\cdot\,\mathrm{CIF}, \qquad
   \text{water}_\text{source} = E\,\cdot\,\mathrm{WUE}_\text{source}, \qquad
   \text{water}_\text{site} = \frac{E}{\mathrm{PUE}}\,\cdot\,\mathrm{WUE}_\text{site}

This guarantees that an estimate stays internally consistent: the carbon figure
always matches the energy figure times the grid intensity of the host.

**No silent extrapolation.** Outside :math:`[\min x_k, \max x_k]` every
estimator returns a result flagged ``extrapolated=True`` with an explicit
message, and the UI shows a warning.  The ``"exact"`` policy refuses outright.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .. import config as C
from ..data.catalog import EnvPoint, ModelRecord

METHODS = ("exact", "linear", "physical")


@dataclasses.dataclass(frozen=True)
class EnvEstimate:
    """Per-request environmental estimate for one (model, output length)."""

    model: str
    query_length: int
    method: str
    energy_wh: float
    carbon_g: float
    water_ml: float
    energy_std_wh: float
    carbon_std_g: float
    water_std_ml: float
    exact: bool
    extrapolated: bool
    note: str = ""

    def mean(self, metric: str) -> float:
        return {"energy": self.energy_wh, "carbon": self.carbon_g,
                "water": self.water_ml}[metric]

    def std(self, metric: str) -> float:
        return {"energy": self.energy_std_wh, "carbon": self.carbon_std_g,
                "water": self.water_std_ml}[metric]

    def robust(self, metric: str, k: float) -> float:
        """Prudent value ``mean + k * std`` (see :mod:`.uncertainty`)."""
        return self.mean(metric) + k * self.std(metric)


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #

def _bracket(points: tuple[EnvPoint, ...], x: float) -> tuple[EnvPoint, EnvPoint, float]:
    """Return the two points bracketing ``x`` and the interpolation weight.

    If ``x`` lies outside the grid the nearest segment is returned and the
    weight falls outside [0, 1] - the caller must flag the extrapolation.
    """
    ordered = sorted(points, key=lambda p: p.query_length)
    if len(ordered) == 1:
        p = ordered[0]
        return p, p, 0.0
    lo, hi = ordered[0], ordered[-1]
    for a, b in zip(ordered, ordered[1:]):
        if a.query_length <= x <= b.query_length:
            lo, hi = a, b
            break
    else:
        if x < ordered[0].query_length:
            lo, hi = ordered[0], ordered[1]
        else:
            lo, hi = ordered[-2], ordered[-1]
    span = hi.query_length - lo.query_length
    w = 0.0 if span == 0 else (x - lo.query_length) / span
    return lo, hi, w


def physical_energy_raw(record: ModelRecord, x: float, scenario: str = "combined") -> float:
    r"""Uncalibrated physical energy in Wh for ``x`` generated tokens.

    ``E = P_eff(scenario) * mean_i(f_i(x) + x / v_i(x)) * 1000 / 3600``
    with the latency/throughput percentiles interpolated linearly in ``x``.
    """
    lo, hi, w = _bracket(record.env_points, x)
    times = []
    for i in range(len(C.TTFT_PERCENTILE_COLUMNS)):
        f_lo, f_hi = lo.ttft_percentiles[i], hi.ttft_percentiles[i]
        v_lo, v_hi = lo.tps_percentiles[i], hi.tps_percentiles[i]
        if not (np.isfinite(f_lo) and np.isfinite(f_hi) and np.isfinite(v_lo) and np.isfinite(v_hi)):
            continue
        f = f_lo + w * (f_hi - f_lo)
        v = v_lo + w * (v_hi - v_lo)
        if v <= 0:
            continue
        times.append(max(f, 0.0) + x / v)
    if not times:
        # Fall back to the single median pair, which is always present for a
        # record kept by the catalog builder.
        f = lo.ttft + w * (hi.ttft - lo.ttft)
        v = lo.tps + w * (hi.tps - lo.tps)
        if v <= 0:
            return float("nan")
        times = [max(f, 0.0) + x / v]
    mean_time_s = float(np.mean(times))
    return record.infra.power_kw(scenario) * mean_time_s / 3600.0 * 1000.0


def derive_from_energy(record: ModelRecord, energy_wh: float) -> tuple[float, float]:
    """Carbon (gCO2e) and total water (mL) implied by an energy figure.

    Both relations were verified exactly on the dataset:
    ``carbon = E * CIF`` and ``water = E * WUE_source + (E / PUE) * WUE_site``.
    """
    infra = record.infra
    carbon = energy_wh * infra.cif
    water = energy_wh * infra.wue_source + (energy_wh / infra.pue) * infra.wue_site
    return carbon, water


# --------------------------------------------------------------------------- #
# Public estimator
# --------------------------------------------------------------------------- #

def estimate(
    record: ModelRecord,
    query_length: float,
    method: str = "physical",
    allow_extrapolation: bool = False,
) -> EnvEstimate:
    """Estimate the per-request footprint of ``record`` for ``query_length`` tokens.

    Parameters
    ----------
    method
        ``"exact"`` only accepts an official category; ``"linear"`` uses the
        piecewise-linear interpolation of the brief; ``"physical"`` uses the
        calibrated physical model (default).  In every case, an exact official
        category short-circuits to the published value.
    allow_extrapolation
        If ``False`` (default) a length outside the model's grid is clamped to
        the nearest category and the estimate is flagged ``extrapolated``.
        If ``True`` the formula is evaluated outside the grid, still flagged.
    """
    if method not in METHODS:
        raise ValueError(f"method doit être dans {METHODS}, reçu {method!r}")

    x = float(query_length)
    if x <= 0:
        raise ValueError("query_length doit être strictement positif.")

    # --- 1. exact hit on an official category -----------------------------
    exact_point = record.point(int(x)) if float(x).is_integer() else None
    if exact_point is not None:
        return EnvEstimate(
            model=record.model, query_length=int(x), method="exact",
            energy_wh=exact_point.energy_mean, carbon_g=exact_point.carbon_mean,
            water_ml=exact_point.water_mean,
            energy_std_wh=exact_point.energy_std, carbon_std_g=exact_point.carbon_std,
            water_std_ml=exact_point.water_std,
            exact=True, extrapolated=False,
            note="Valeur officielle du dataset (catégorie de longueur exacte).",
        )

    lo_x, hi_x = record.length_range
    outside = x < lo_x or x > hi_x
    note = ""
    if method == "exact":
        raise ValueError(
            f"{record.model}: {int(x)} tokens n'est pas une catégorie officielle "
            f"({record.lengths}). Choisissez une autre méthode d'estimation."
        )
    if outside and not allow_extrapolation:
        x_used = min(max(x, lo_x), hi_x)
        note = (f"Longueur {int(x)} hors de l'intervalle couvert {record.lengths} ; "
                f"estimation bornée à {int(x_used)} tokens (pas d'extrapolation).")
        x = x_used
        exact_point = record.point(int(x))
        if exact_point is not None:
            return EnvEstimate(
                model=record.model, query_length=int(x), method="exact",
                energy_wh=exact_point.energy_mean, carbon_g=exact_point.carbon_mean,
                water_ml=exact_point.water_mean,
                energy_std_wh=exact_point.energy_std, carbon_std_g=exact_point.carbon_std,
                water_std_ml=exact_point.water_std,
                exact=True, extrapolated=True, note=note,
            )
    elif outside:
        note = (f"Extrapolation explicite au-delà de l'intervalle {record.lengths} : "
                "à interpréter avec prudence.")

    lo, hi, w = _bracket(record.env_points, x)

    # --- relative uncertainty is interpolated, never invented -------------
    def interp(attr_lo: float, attr_hi: float) -> float:
        return attr_lo + w * (attr_hi - attr_lo)

    if method == "linear":
        energy = interp(lo.energy_mean, hi.energy_mean)
        carbon = interp(lo.carbon_mean, hi.carbon_mean)
        water = interp(lo.water_mean, hi.water_mean)
    else:  # physical
        raw = physical_energy_raw(record, x)
        raw_lo = physical_energy_raw(record, lo.query_length)
        raw_hi = physical_energy_raw(record, hi.query_length)
        c_lo = lo.energy_mean / raw_lo if raw_lo and np.isfinite(raw_lo) and raw_lo > 0 else 1.0
        c_hi = hi.energy_mean / raw_hi if raw_hi and np.isfinite(raw_hi) and raw_hi > 0 else 1.0
        calib = interp(c_lo, c_hi)
        energy = raw * calib
        if not np.isfinite(energy) or energy <= 0:
            energy = interp(lo.energy_mean, hi.energy_mean)
            note = (note + " " if note else "") + \
                "Modèle physique indisponible, repli sur l'interpolation linéaire."
            carbon = interp(lo.carbon_mean, hi.carbon_mean)
            water = interp(lo.water_mean, hi.water_mean)
        else:
            carbon, water = derive_from_energy(record, energy)

    # Uncertainty: keep the *relative* dispersion of the dataset and apply it
    # to the interpolated mean.  Interpolating the std directly would be equally
    # defensible; using the relative form keeps sigma/mu continuous.
    def rel_std(metric: str) -> float:
        rl = lo.std(metric) / lo.mean(metric) if lo.mean(metric) else 0.0
        rh = hi.std(metric) / hi.mean(metric) if hi.mean(metric) else 0.0
        return interp(rl, rh)

    return EnvEstimate(
        model=record.model, query_length=int(round(x)), method=method,
        energy_wh=float(energy), carbon_g=float(carbon), water_ml=float(water),
        energy_std_wh=float(energy * rel_std("energy")),
        carbon_std_g=float(carbon * rel_std("carbon")),
        water_std_ml=float(water * rel_std("water")),
        exact=False, extrapolated=outside,
        note=note or f"Interpolation {method} entre {lo.query_length} et {hi.query_length} tokens.",
    )


# --------------------------------------------------------------------------- #
# Validation of the interpolation hypothesis
# --------------------------------------------------------------------------- #

def masked_midpoint_validation(
    records: list[ModelRecord],
    methods: tuple[str, ...] = ("linear", "physical"),
) -> list[dict]:
    """Hide a known intermediate category and compare the estimate to the truth.

    For every model with at least three official length categories, the middle
    category is removed from the record, the remaining categories are used to
    estimate it, and the relative error against the published value is reported.
    This is the honesty check demanded by the brief; its result is reported in
    ``docs/METHODOLOGY.md`` and is **not** flattering: the dataset measures each
    length category in an independent run, so the latency and throughput of the
    same model differ substantially between categories and no interpolation on a
    single snapshot can remove that.
    """
    out: list[dict] = []
    for rec in records:
        pts = sorted(rec.env_points, key=lambda p: p.query_length)
        if len(pts) < 3:
            continue
        mid_idx = len(pts) // 2
        for mid_idx in range(1, len(pts) - 1):
            target = pts[mid_idx]
            kept = tuple(p for i, p in enumerate(pts) if i != mid_idx)
            reduced = dataclasses.replace(rec, env_points=kept)
            row = {"model": rec.model, "company": rec.company,
                   "query_length": target.query_length,
                   "truth_energy_wh": target.energy_mean,
                   "truth_carbon_g": target.carbon_mean,
                   "truth_water_ml": target.water_mean}
            for m in methods:
                est = estimate(reduced, target.query_length, method=m)
                for metric, truth in (("energy", target.energy_mean),
                                      ("carbon", target.carbon_mean),
                                      ("water", target.water_mean)):
                    pred = est.mean(metric)
                    row[f"{m}_{metric}_pred"] = pred
                    row[f"{m}_{metric}_rel_err_pct"] = (
                        (pred - truth) / truth * 100.0 if truth else math.nan
                    )
            out.append(row)
    return out
