"""Environmental, timing, capability and uncertainty models."""

from __future__ import annotations

import numpy as np
import pytest

from src import config as C
from src.mathematical_models import capability, environment as env, timing
from src.mathematical_models.uncertainty import NOMINAL, robust


def _multi(catalog):
    return [r for r in catalog if len(r.lengths) >= 3]


# ------------------------------------------------------------------ environment
def test_exact_length_returns_published_value(catalog):
    for r in catalog[:20]:
        for p in r.env_points:
            for method in ("physical", "linear"):
                e = env.estimate(r, p.query_length, method=method)
                assert e.exact
                assert e.energy_wh == pytest.approx(p.energy_mean)
                assert e.carbon_g == pytest.approx(p.carbon_mean)
                assert e.water_ml == pytest.approx(p.water_mean)


def test_linear_interpolation_is_between_neighbours(catalog):
    r = _multi(catalog)[0]
    lo, hi = r.lengths[0], r.lengths[1]
    x = (lo + hi) / 2
    e = env.estimate(r, x, method="linear")
    a, b = r.point(lo).energy_mean, r.point(hi).energy_mean
    assert min(a, b) - 1e-12 <= e.energy_wh <= max(a, b) + 1e-12
    assert e.energy_wh == pytest.approx((a + b) / 2)
    assert not e.exact and not e.extrapolated


def test_derived_metrics_follow_dataset_identities(catalog):
    for r in _multi(catalog)[:15]:
        e = env.estimate(r, 650, method="physical")
        assert e.carbon_g == pytest.approx(e.energy_wh * r.infra.cif, rel=1e-6)
        water = e.energy_wh * r.infra.wue_source + e.energy_wh / r.infra.pue * r.infra.wue_site
        assert e.water_ml == pytest.approx(water, rel=1e-6)


def test_out_of_range_is_clamped_and_flagged(catalog):
    r = catalog[0]
    hi = r.length_range[1]
    e = env.estimate(r, hi * 3, method="physical")
    assert e.extrapolated
    assert e.energy_wh == pytest.approx(r.point(hi).energy_mean)
    assert e.note


def test_estimates_monotone_in_length(catalog):
    r = _multi(catalog)[0]
    xs = np.linspace(r.length_range[0], r.length_range[1], 9)
    vals = [env.estimate(r, x, method="linear").energy_wh for x in xs]
    pts = [r.point(l).energy_mean for l in r.lengths]
    if all(np.diff(pts) >= 0):
        assert all(np.diff(vals) >= -1e-12)


def test_masked_midpoint_validation_runs(catalog):
    rows = env.masked_midpoint_validation(catalog)
    assert len(rows) >= 30
    errs = [abs(r["physical_energy_rel_err_pct"]) for r in rows]
    assert np.isfinite(errs).all()


def test_unknown_method_rejected(catalog):
    with pytest.raises(ValueError):
        env.estimate(catalog[0], 500, method="magic")


# ------------------------------------------------------------------ timing
def test_time_formula_no_double_counting(catalog):
    r = catalog[0]
    p = r.env_points[0]
    t = timing.estimate_time(r, p.query_length)
    assert t.seconds == pytest.approx(p.ttft + (p.query_length - 1) / p.tps, rel=1e-9)


def test_time_band_and_published_rows(catalog):
    # NB: the dataset's TTFT/throughput differ between length rows (e.g. some
    # reasoning models publish a longer TTFT at 300 than at 1500 tokens), so
    # total time is NOT required to grow across published rows.  What must
    # hold: the formula at each published row, and P5 <= P95.
    for r in [r for r in catalog if r.length_range == (300, 1500)][:20]:
        for x in r.lengths:
            t = timing.estimate_time(r, x)
            p = r.point(x)
            assert t.seconds == pytest.approx(p.ttft + (x - 1) / p.tps, rel=1e-9)
            lo, hi = sorted((t.p5_seconds, t.p95_seconds))
            assert 0 < lo <= hi
        # between two published rows the estimate stays within their band
        a, b = timing.estimate_time(r, 300).seconds, timing.estimate_time(r, 1000).seconds
        mid = timing.estimate_time(r, 650).seconds
        assert min(a, b) * 0.5 <= mid <= max(a, b) * 1.5


def test_time_out_of_range_is_flagged(catalog):
    single = [r for r in catalog if len(r.lengths) == 1]
    assert single, "le snapshot de référence contient des modèles à une seule longueur"
    t = timing.estimate_time(single[0], 5000)
    assert not t.exact and "hors de l'intervalle" in t.note


# ------------------------------------------------------------------ capability
def test_proxy_families_are_flagged(catalog):
    for r in catalog:
        s = capability.score_model(r, "translation")
        if s.available:
            assert s.is_proxy


def test_scores_bounded_and_never_invented(catalog):
    for r in catalog:
        for tt in C.TASK_TYPES:
            s = capability.score_model(r, tt)
            if s.available:
                assert 0.0 <= s.score <= 100.0
            else:
                assert s.score is None and s.note


def test_partial_coverage_below_threshold_is_not_eligible(catalog):
    found = False
    for r in catalog:
        for tt in C.TASK_TYPES:
            s = capability.score_model(r, tt)
            if s.score is None and 0 < s.coverage < C.DEFAULT_MIN_COVERAGE:
                found = True
                assert "Couverture insuffisante" in s.note
    assert found, "au moins un cas de couverture partielle attendu au snapshot de référence"


def test_unknown_task_type(catalog):
    with pytest.raises(KeyError):
        capability.score_model(catalog[0], "astrologie")


def test_mapping_table_documents_every_family():
    rows = capability.mapping_table()
    assert {r["task_type"] for r in rows} == set(C.TASK_TYPES)


# ------------------------------------------------------------------ uncertainty
def test_robust_policy_adds_k_sigma():
    assert NOMINAL.value(10.0, 2.0) == 10.0
    assert robust(1.5).value(10.0, 2.0) == pytest.approx(13.0)
    assert robust(1.0).effective_latency_percentile != NOMINAL.effective_latency_percentile
