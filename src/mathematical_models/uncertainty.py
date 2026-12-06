r"""Uncertainty handling: nominal vs robust environmental figures.

The dataset publishes, for each of energy / carbon / water, a mean **and a
standard deviation**, in three scenarios (Min, Max, Combined).  Two facts were
verified exactly on the reference snapshot (relative deviation < 1e-8):

.. math::

   \text{Mean Combined} = \tfrac12(\text{Mean Max} + \text{Mean Min}), \qquad
   \text{Std Combined}  = \tfrac12(\text{Std Max}  + \text{Std Min})

so the "Combined" column really is the midpoint of the two utilisation
scenarios, and its standard deviation is the midpoint of theirs.

Two decision modes are offered:

**Nominal** - plan with the published means.

**Robust** - plan with a prudent value

.. math:: E_\text{robust} = \mu + k\,\sigma

The coefficient :math:`k` is a configurable *risk aversion knob*, not a
statistical confidence level.  **This is not a confidence interval.** The
dataset does not document the distribution behind :math:`\sigma`, the number of
underlying observations, or their independence, so no coverage probability can
be claimed.  What can be said is purely ordinal: a larger :math:`k` makes the
planner prefer models whose published dispersion is smaller.  For reference,
:math:`k = 1` and :math:`k = 2` would correspond to 84 % and 98 % one-sided
coverage *if* the underlying quantity were Gaussian - an assumption this project
does not make and does not need.

A scenario-based alternative is also provided: ``scenario="max"`` plans with the
dataset's own worst-case utilisation column, which requires no distributional
assumption at all.
"""

from __future__ import annotations

import dataclasses

from .. import config as C

MODES = ("nominal", "robust")


@dataclasses.dataclass(frozen=True)
class UncertaintyPolicy:
    """How the optimiser converts a (mean, std) pair into a planning value."""

    mode: str = "nominal"
    k: float = C.DEFAULT_ROBUST_K
    latency_percentile: str = "median"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode doit être dans {MODES}, reçu {self.mode!r}")
        if self.k < 0:
            raise ValueError("k doit être >= 0.")

    @property
    def effective_k(self) -> float:
        return 0.0 if self.mode == "nominal" else float(self.k)

    def value(self, mean: float, std: float) -> float:
        """Planning value for one environmental quantity."""
        return float(mean) + self.effective_k * float(std)

    @property
    def effective_latency_percentile(self) -> str:
        if self.mode == "robust" and self.latency_percentile == "median":
            return "p95"
        return self.latency_percentile

    def describe(self) -> str:
        if self.mode == "nominal":
            return ("Mode nominal : consommations moyennes publiées, latence médiane. "
                    "Aucune marge de prudence appliquée.")
        return (f"Mode robuste : valeur de planification µ + {self.k:g}·σ pour l'énergie, "
                f"le carbone et l'eau, latence au percentile "
                f"{self.effective_latency_percentile.upper()}. "
                "k est un curseur d'aversion au risque, PAS un intervalle de confiance "
                "(voir docs/LIMITATIONS.md).")


NOMINAL = UncertaintyPolicy("nominal")


def robust(k: float = C.DEFAULT_ROBUST_K) -> UncertaintyPolicy:
    return UncertaintyPolicy("robust", k)


def relative_dispersion(mean: float, std: float) -> float:
    """``std / mean``, the only scale-free summary of the published dispersion."""
    return float(std) / float(mean) if mean else float("nan")
