"""Evaluation harness, charts and Streamlit pages (smoke)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.evaluation import benchmark as B
from src.optimization.problem import Budgets
from src.simulation.scenarios import list_scenarios, load_scenario
from src.visualization import charts

ROOT = Path(__file__).resolve().parents[1]


def test_scenarios_are_labelled_synthetic():
    paths = list_scenarios()
    assert paths
    for p in paths:
        sc = load_scenario(p)
        assert sc["synthetic"] is True and sc["disclaimer"]


def test_compare_approaches_five_rows(catalog, scenario):
    res = B.compare_approaches(scenario["tasks"], catalog, scenario["budgets"],
                               scenario["concurrency"], dynamic_events=scenario["dynamic_events"],
                               time_limit_s=20)
    t = res["table"]
    assert len(t) == 5
    assert t.loc[0, "Contraintes respectées"] == "NON"
    assert (t.loc[1:, "Contraintes respectées"] == "oui").all()
    assert isinstance(t.loc[4, "Réduction énergie vs B1 (%)"], str)


def test_reductions_not_comparable_when_tasks_differ(catalog, scenario):
    res = B.compare_approaches(scenario["tasks"], catalog, Budgets(energy_wh=12.0),
                               scenario["concurrency"], time_limit_s=20)
    row = res["table"].set_index("Approche").loc["Approche 3 — Optimisation globale"]
    assert "non comparable" in str(row["Réduction énergie vs B1 (%)"])


def test_physical_identities_hold(snapshot):
    d = B.physical_identity_study(snapshot)
    exact = d.iloc[:6]
    assert (exact["Écart relatif max"] < 1e-5).all()
    phys = d.iloc[6]
    assert 0.98 < phys["Ratio médian"] < 1.06


def test_synthetic_workflow_reproducible():
    a = B.synthetic_workflow(10, seed=3)
    b = B.synthetic_workflow(10, seed=3)
    assert [t.as_dict() for t in a] == [t.as_dict() for t in b]


def test_charts_build(catalog, scenario, snapshot):
    from src.optimization import milp
    from src.optimization.problem import build_problem
    prob = build_problem(scenario["tasks"], catalog, budgets=scenario["budgets"])
    sol = milp.solve(prob, time_limit_s=20)
    assert charts.gantt(sol.to_frame()).data
    assert charts.budget_meter("x", 1.0, 2.0, "Wh").data
    models = sorted(snapshot["Model"].unique())[:3]
    assert charts.energy_vs_length(snapshot, models, "Mean Combined Energy (Wh)", "Wh").data


PAGES = sorted((ROOT / "views").glob("*.py"))


@pytest.fixture(scope="module")
def app_test():
    try:
        import pyarrow  # noqa: F401  (st.dataframe needs it)
    except Exception as exc:  # pragma: no cover - environment-specific
        pytest.skip(f"pyarrow non chargeable dans cet environnement : {exc}")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_streamlit_page_runs(app_test, page):
    app_test.switch_page(f"views/{page.name}")
    app_test.run()
    assert not app_test.exception, [e.value for e in app_test.exception]


def test_optimisation_button(app_test):
    app_test.switch_page("views/3_Moteur_d_optimisation.py")
    app_test.run()
    btn = [b for b in app_test.button if b.label == "Optimiser"]
    if not btn:  # form submit buttons are exposed separately
        btn = [b for b in app_test.get("form_submit_button") if getattr(b, "label", "") == "Optimiser"]
    assert btn, "bouton Optimiser introuvable"
    btn[0].click()
    app_test.run()
    assert not app_test.exception, [e.value for e in app_test.exception]
    assert any("OPTIMAL" in m.value for m in app_test.markdown)
