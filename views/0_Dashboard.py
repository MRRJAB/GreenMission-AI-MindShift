"""Dashboard — page d'accueil."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.optimization import baselines, milp  # noqa: E402
from src.optimization.problem import ObjectiveSpec, build_problem  # noqa: E402
from src.ui import state  # noqa: E402
from src.visualization import charts  # noqa: E402

state.page_header("GreenMission AI",
                  "Affecter chaque tâche d'un workflow multi-agents au LLM le plus sobre "
                  "qui satisfait la qualité, les délais, les dépendances et les budgets.")

df, report, ref_date, coverage = state.dataset()
snap, records, quality = state.current_catalog()
ss = st.session_state

# --------------------------------------------------------------------------- KPIs dataset
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Lignes", f"{report.n_rows_raw:,}".replace(",", " "))
c2.metric("Snapshots", report.n_snapshots, help=f"{report.date_min.date()} → {report.date_max.date()}")
c3.metric("Modèles", report.n_models, help="Modèles distincts sur tout l'historique")
c4.metric("Au snapshot", len(records), help=f"Modèles présents au snapshot {state.current_snapshot_date()}")
c5.metric("Tâches", len(ss.tasks), help="Tâches du workflow courant")

state.synthetic_banner()


# --------------------------------------------------------------------------- quick run
@st.cache_data(show_spinner="Optimisation du workflow courant…")
def quick_run(tasks_json: str, budgets_key: tuple, concurrency: int, date: str):
    from src.optimization.problem import Budgets, tasks_from_json
    tasks = tasks_from_json(tasks_json)
    _, recs, _ = state.catalog_for(date)
    b = Budgets(*budgets_key)
    prob = build_problem(tasks, recs, budgets=b, concurrency=concurrency)
    opt = milp.solve(prob, ObjectiveSpec(mode="single", primary="min_energy"), time_limit_s=20)
    ref = baselines.always_powerful(prob)
    return prob, opt, ref


from src.optimization.problem import tasks_to_json  # noqa: E402

b = ss.budgets
prob, opt, ref = quick_run(tasks_to_json(ss.tasks), (b.energy_wh, b.carbon_g, b.water_ml),
                           int(ss.concurrency), state.current_snapshot_date())

st.subheader("Plan optimal du workflow courant (objectif : énergie minimale)")
if not opt.feasible:
    st.error("Aucun plan ne respecte toutes les contraintes : "
             + " ; ".join(opt.infeasibility_reasons[:3]))
    for s in opt.suggestions:
        st.write("•", s)
else:
    same = {p.task_id for p in opt.executed} == {p.task_id for p in ref.executed}
    st.caption("Les écarts (flèches) sont mesurés par rapport à la baseline « Always Powerful » "
               "(modèle au plus haut indice d'intelligence pour toutes les tâches), sur les mêmes tâches.")
    k1, k2, k3, k4, k5 = st.columns(5)

    def delta(metric):
        if not same or ref.total(metric) == 0:
            return None
        return f"{(opt.total(metric) - ref.total(metric)) / ref.total(metric) * 100:+.1f} %"

    k1.metric("Énergie (Wh)", f"{opt.total_energy_wh:.2f}", delta(C.ENV_METRICS[0]), delta_color="inverse")
    k2.metric("Carbone (g)", f"{opt.total_carbon_g:.2f}", delta("carbon"), delta_color="inverse")
    k3.metric("Eau (mL)", f"{opt.total_water_ml:.1f}", delta("water"), delta_color="inverse")
    k4.metric("Temps (s)", f"{opt.makespan_s:.0f}",
              f"{opt.makespan_s - ref.makespan_s:+.0f} s", delta_color="inverse")
    k5.metric("Exécutées", f"{opt.n_executed}/{len(opt.placements)}",
              f"{opt.n_deferred} reportée(s)" if opt.n_deferred else None, delta_color="off")
    audit = opt.audit(prob)
    st.markdown(
        state.badge(f"Statut solveur : {opt.status}", "ok" if opt.status == "OPTIMAL" else "warn")
        + state.badge("Toutes les contraintes respectées" if audit.satisfied else "Contrainte violée",
                      "ok" if audit.satisfied else "bad")
        + state.badge(f"Référence : {ref.extra.get('reference_model')}", "info")
        + (state.badge("Comparaison sur les mêmes tâches", "info") if same else
           state.badge("Tâches exécutées différentes : réduction non comparable", "warn")),
        unsafe_allow_html=True)
    if not ref.audit(prob).satisfied:
        st.caption("⚠️ Le plan « Always Powerful » viole au moins une contrainte de ce workflow "
                   f"({', '.join(v['contrainte'] for v in ref.audit(prob).violations())}).")
    st.plotly_chart(charts.gantt(opt.to_frame(), title="Planning optimal par LLM"),
                    width="stretch")

# --------------------------------------------------------------------------- navigation
st.subheader("Parcours")
n1, n2, n3 = st.columns(3)
with n1:
    st.markdown("**1 · Comprendre les données**")
    st.page_link("views/1_Exploration_du_dataset.py", label="Exploration du dataset", icon="📊")
    st.page_link("views/2_Workflow_Builder.py", label="Workflow Builder", icon="🧩")
with n2:
    st.markdown("**2 · Optimiser**")
    st.page_link("views/3_Moteur_d_optimisation.py", label="Moteur d'optimisation", icon="⚙️")
    st.page_link("views/4_Simulation_dynamique.py", label="Simulation dynamique", icon="⏱️")
with n3:
    st.markdown("**3 · Prouver**")
    st.page_link("views/5_Durabilite_et_Benchmark.py", label="Durabilité & Benchmark", icon="🌍")

with st.expander("Ce que fait — et ne fait pas — GreenMission AI"):
    st.markdown(f"""
* **Données** : uniquement les colonnes publiées de `master_environmental_dataset.csv`
  (énergie, carbone, eau, latences, débits, infrastructure, benchmarks), snapshot
  **{state.current_snapshot_date()}** — jamais de mélange de dates.
* **Moteur** : programmation linéaire en nombres entiers (SciPy / HiGHS) pour l'affectation,
  ordonnancement exact indexé dans le temps, coupes de Benders logiques ; recherche
  exhaustive pour vérifier l'optimalité sur les petites instances.
* **Qualité** : score de *capacité* construit sur les benchmarks publiés — ce n'est **pas**
  une probabilité de réussite ; les familles sans benchmark dédié sont signalées *proxy*.
* **Incertitude** : mode robuste µ + k·σ sur les écarts-types publiés (marge prudente,
  pas un intervalle de confiance).
* **Aucun apprentissage automatique** n'est utilisé pour décider.
""")
