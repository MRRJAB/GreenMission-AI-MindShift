r"""Execution-time estimation.

The dataset documents ``First AnswerToken (s)`` as *"délai avant le premier
token de réponse, inclut la phase de réflexion des modèles de raisonnement
(jusqu'à plus de 230 s)"*.  It therefore already contains the thinking phase,
and the generation of the first token.  To avoid double counting, the remaining
tokens - and only those - are charged at the generation throughput:

.. math:: T(x) \;=\; \text{TTFT} \;+\; \frac{x - 1}{\text{MedianTokens/s}}

With :math:`x = 300` and a typical TTFT of 16 s the ``-1`` is negligible, but it
makes :math:`T(1) = \text{TTFT}` exactly, which is the correct boundary
condition.

A **latency band** is also provided.  A slow request combines a long
time-to-first-token with a *low* throughput, so the pessimistic bound is
``P95 TTFT + (x-1) / P5 tokens/s`` and the optimistic one
``P5 TTFT + (x-1) / P95 tokens/s`` (the ``P95Tokens/s`` column is the *fast*
end of throughput).  Because the percentile columns measure the *first chunk*
(which, for some reasoning models, precedes the first answer token), the ratio
of these bounds to the median pairing is applied to the main estimate rather
than mixing the two series.  These are conservative bounds, not exact
percentiles of the sum.  The optimiser uses the median by default and the pessimistic bound in
robust mode.

All times are **estimates** derived from published benchmark percentiles, not
measurements of the user's own traffic.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .. import config as C
from ..data.catalog import ModelRecord
from .environment import _bracket


@dataclasses.dataclass(frozen=True)
class TimeEstimate:
    model: str
    query_length: int
    seconds: float
    ttft_s: float
    tps: float
    p5_seconds: float
    p95_seconds: float
    exact: bool
    note: str = ""

    @property
    def generation_seconds(self) -> float:
        return max(self.seconds - self.ttft_s, 0.0)


def estimate_time(
    record: ModelRecord,
    query_length: float,
    percentile: str = "median",
) -> TimeEstimate:
    """Estimated wall-clock time for one request of ``query_length`` output tokens.

    ``percentile`` selects the latency scenario: ``"median"`` (default),
    ``"p5"`` (optimistic) or ``"p95"`` (pessimistic, used in robust mode).
    """
    x = float(query_length)
    if x <= 0:
        raise ValueError("query_length doit être strictement positif.")

    point = record.point(int(x)) if float(x).is_integer() else None
    if point is not None:
        ttft, tps = point.ttft, point.tps
        ttfts, tpss = point.ttft_percentiles, point.tps_percentiles
        exact, note = True, "Latence et débit officiels du dataset."
    else:
        lo_x, hi_x = record.length_range
        clamped = not (lo_x <= x <= hi_x)
        x = min(max(x, lo_x), hi_x)
        lo, hi, w = _bracket(record.env_points, x)
        ttft = lo.ttft + w * (hi.ttft - lo.ttft)
        tps = lo.tps + w * (hi.tps - lo.tps)
        ttfts = tuple(a + w * (b - a) for a, b in zip(lo.ttft_percentiles, hi.ttft_percentiles))
        tpss = tuple(a + w * (b - a) for a, b in zip(lo.tps_percentiles, hi.tps_percentiles))
        exact = False
        note = (f"Latence interpolée entre {lo.query_length} et {hi.query_length} tokens "
                "(estimation).")
        if clamped:
            note = (f"Longueur demandée hors de l'intervalle publié [{lo_x}, {hi_x}] : "
                    f"valeur bornée à {x:.0f} tokens (aucune extrapolation).")

    def total(f: float, v: float) -> float:
        if not np.isfinite(f) or not np.isfinite(v) or v <= 0:
            return float("nan")
        return max(f, 0.0) + max(x - 1.0, 0.0) / v

    # Latency scenarios.  A *slow* request has a long first-token delay AND a
    # low throughput, so the pessimistic bound pairs the high TTFT percentile
    # with the LOW throughput percentile (P95 TTFT + x / P5 tokens/s), and the
    # optimistic bound the reverse.  (Pairing P95 with P95 would mix a slow
    # start with the fastest decoding.)  These are conservative bounds, not
    # the exact percentiles of the sum, which the dataset does not publish.
    n = min(len(ttfts), len(tpss))
    pairs = {"p5": (0, n - 1), "p25": (1, n - 2), "median": (2, 2),
             "p75": (n - 2, 1), "p95": (n - 1, 0)} if n == 5 else {}

    def scen(name: str) -> float:
        if not pairs:
            return float("nan")
        a, b = pairs[name]
        return total(ttfts[a], tpss[b])

    # The percentile columns describe the *first chunk*, which for some
    # reasoning models arrives before the first *answer* token (their P95
    # first chunk can be below ``First AnswerToken``).  The two series are
    # therefore not mixed: the published dispersion is applied as a RATIO to
    # the answer-token estimate, so the band always brackets it.
    base = total(ttft, tps)
    med = scen("median")

    def scaled(name: str) -> float:
        v = scen(name)
        if not (np.isfinite(v) and np.isfinite(med) and med > 0 and np.isfinite(base)):
            return float("nan")
        return base * v / med

    if not np.isfinite(base):
        base = med
    chosen = base
    if percentile != "median":
        cand = scaled(percentile)
        if np.isfinite(cand):
            chosen = max(cand, base) if percentile in ("p75", "p95") else min(cand, base)
    lo_band = scaled("p5")
    hi_band = scaled("p95")
    lo_band = min(lo_band, base) if np.isfinite(lo_band) else base
    hi_band = max(hi_band, base) if np.isfinite(hi_band) else base

    return TimeEstimate(
        model=record.model, query_length=int(round(x)),
        seconds=float(chosen), ttft_s=float(ttft), tps=float(tps),
        p5_seconds=float(lo_band),
        p95_seconds=float(hi_band),
        exact=exact, note=note,
    )
