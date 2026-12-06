from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.mathematical_models.uncertainty import NOMINAL, robust  # noqa: E402
from src.optimization import baselines, engine, pareto  # noqa: E402
from src.optimization.problem import OBJECTIVES, ObjectiveSpec, build_problem  # noqa: E402
from src.ui import state  # noqa: E402
from src.visualization import charts  # noqa: E402

state.page_header("Moteur d'optimisation",
                  "Affectation tâches → LLM et ordonnancement, résolus exactement puis audités.")
ss = st.session_state
snap, records, _ = state.current_catalog()
state.synthetic_banner()

CRITERIA = ["min_energy", "min_carbon", "min_water", "min_makespan", "max_capability"]

# ---------------------------------------------------------------- settings
with st.form("opt_form"):
    st.subheader("Paramètres")
    c1, c2, c3 = st.columns(3)
    mode = c1.radio("Formulation", ["Objectif unique", "Somme pondérée normalisée", "Lexicographique"])
    primary = c1.selectbox("Objectif principal", CRITERIA, format_func=lambda k: OBJECTIVES[k])
    with c2:
        st.markdown("**Poids (somme pondérée)**")
        w_e = st.slider("Énergie", 0.0, 1.0, 0.4, 0.05)
        w_c = st.slider("Capacité", 0.0, 1.0, 0.35, 0.05)
        w_t = st.slider("Temps total", 0.0, 1.0, 0.25, 0.05)
        w_co2 = st.slider("Carbone", 0.0, 1.0, 0.0, 0.05)
        w_h2o = st.slider("Eau", 0.0, 1.0, 0.0, 0.05)
        lex = st.multiselect("Ordre lexicographique", CRITERIA, default=["min_energy", "max_capability"],
                             format_func=lambda k: OBJECTIVES[k])
    with c3:
        uncertainty = st.radio("Incertitude", ["Nominal (moyennes)", "Robuste (µ + k·σ)"])
        st.caption(f"k = {ss.robust_k:g} (modifiable dans le Workflow Builder)")
        method = st.selectbox("Estimation entre catégories", ["physical", "linear"],
                              format_func=lambda m: {"physical": "Modèle physique calibré",
                                                     "linear": "Interpolation linéaire"}[m])
        backs = engine.available_backends()
        usable = [k for k, v in backs.items() if v["available"]]
        backend = st.selectbox("Méthode de résolution", usable, format_func=lambda k: backs[k]["label"])
        tl = st.number_input("Limite de temps (s)", 5, 300, 30)
    run = st.form_submit_button("Optimiser", type="primary")

unavailable = {k: v for k, v in engine.available_backends().items() if not v["available"]}
for k, v in unavailable.items():
    st.caption(f"ℹ️ {v['label']} indisponible sur cette machine : {v['reason']}")

if run:
    if mode == "Objectif unique":
        spec = ObjectiveSpec(mode="single", primary=primary)
    elif mode == "Somme pondérée normalisée":
        weights = {k: v for k, v in {"min_energy": w_e, "max_capability": w_c, "min_makespan": w_t,
                                     "min_carbon": w_co2, "min_water": w_h2o}.items() if v > 0}
        spec = ObjectiveSpec(mode="weighted", weights=weights or {"min_energy": 1.0})
    else:
        spec = ObjectiveSpec(mode="lexicographic", priority_order=tuple(lex or ["min_energy"]))
    policy = NOMINAL if uncertainty.startswith("Nominal") else robust(ss.robust_k)
    try:
        prob = build_problem(ss.tasks, records, budgets=ss.budgets, policy=policy,
                             unavailable_models=ss.unavailable_models, estimation_method=method,
                             concurrency=ss.concurrency)
        if backend == "exhaustive" and spec.mode != "single":
            st.error("La recherche exhaustive ne traite que les objectifs uniques.")
            st.stop()
        with st.spinner("Résolution…"):
            sol = engine.optimize(prob, spec, backend=backend, time_limit_s=float(tl))
            ref = baselines.always_powerful(prob)
            greedy = baselines.greedy(prob)
        ss.last_result = {"problem": prob, "solution": sol, "ref": ref, "greedy": greedy, "spec": spec}
        ss.pop("pareto", None)
    except Exception as exc:
        st.error(f"Résolution impossible : {exc}")

res = ss.get("last_result")
if not res:
    st.info("Réglez les paramètres puis cliquez sur **Optimiser**.")
    st.stop()

prob, sol, ref, greedy = res["problem"], res["solution"], res["ref"], res["greedy"]

# ---------------------------------------------------------------- result
st.subheader("Résultat")
if not sol.feasible:
    st.error(f"**{sol.status}** — aucun plan ne satisfait toutes les contraintes.")
    for r in sol.infeasibility_reasons:
        st.write("•", r)
    if sol.suggestions:
        st.markdown("**Relâchements possibles (jamais appliqués automatiquement) :**")
        for s in sol.suggestions:
            st.write("→", s)
    st.stop()

audit = sol.audit(prob)
st.markdown(
    state.badge(f"{sol.method}", "info")
    + state.badge(f"Statut : {sol.status}", "ok" if sol.status == "OPTIMAL" else "warn")
    + state.badge("Contraintes respectées" if audit.satisfied else "Contrainte violée",
                  "ok" if audit.satisfied else "bad")
    + state.badge(sol.policy_description or prob.policy.describe(), "info")
    + state.badge(f"Calcul : {sol.solve_time_s:.2f} s", "info"),
    unsafe_allow_html=True)
if sol.status == "FEASIBLE" and sol.extra.get("n_unproven_cuts"):
    st.caption("Statut FEASIBLE : au moins une coupe d'ordonnancement n'a pas pu être prouvée ; "
               "le plan est valide mais son optimalité n'est pas garantie.")

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Énergie (Wh)", f"{sol.total_energy_wh:.2f}")
k2.metric("Carbone (gCO2e)", f"{sol.total_carbon_g:.2f}")
k3.metric("Eau (mL)", f"{sol.total_water_ml:.1f}")
k4.metric("Temps total (s)", f"{sol.makespan_s:.1f}")
k5.metric("Capacité pondérée", f"{sol.weighted_mean_capability:.1f}",
          help="Proxy fondé sur les benchmarks publiés — pas une probabilité de réussite.")
k6.metric("Exécutées / reportées", f"{sol.n_executed} / {sol.n_deferred}")

for m in C.ENV_METRICS:
    lim = prob.budgets.remaining(m)
    if lim is not None:
        st.plotly_chart(charts.budget_meter(f"Budget {C.ENV_LABELS[m].lower()}", sol.total(m), lim,
                                            C.ENV_UNITS[m]), width="stretch")

st.plotly_chart(charts.gantt(sol.to_frame()), width="stretch")

frame = sol.to_frame()
st.markdown("**Affectations et justification**")
st.dataframe(frame.drop(columns=["Explication"]), width="stretch", hide_index=True)
with st.expander("Pourquoi ce modèle ? — explication tâche par tâche", expanded=True):
    for p in sorted(sol.placements, key=lambda q: q.task_id):
        icon = "⏸️" if p.deferred else "✅"
        st.markdown(f"{icon} **{p.task_id} — {p.task_name}** → "
                    f"{'reportée' if p.deferred else p.model}")
        if p.explanation:
            st.caption(p.explanation)

with st.expander("Audit indépendant des contraintes"):
    st.dataframe(pd.DataFrame(audit.details), width="stretch", hide_index=True)

# ---------------------------------------------------------------- comparison
st.subheader("Comparaison immédiate")
rows = []
for name, s in [("Baseline 1 — Always Powerful", ref), ("Baseline 2 — Greedy", greedy),
                ("Plan optimisé", sol)]:
    a = s.audit(prob)
    rows.append({"Approche": name, "Énergie (Wh)": round(s.total_energy_wh, 4),
                 "Carbone (gCO2e)": round(s.total_carbon_g, 4), "Eau (mL)": round(s.total_water_ml, 3),
                 "Temps total (s)": round(s.makespan_s, 1),
                 "Capacité pondérée": round(s.weighted_mean_capability, 2),
                 "Exécutées": s.n_executed,
                 "Contraintes respectées": "oui" if a.satisfied else "NON",
                 "Violations": "; ".join(v["contrainte"] for v in a.violations())})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------- pareto
st.subheader("Front de Pareto énergie / capacité")
if st.button("Calculer le front (stratégies nommées + ε-contrainte)"):
    with st.spinner("Résolution d'une dizaine de MILP…"):
        ss.pareto = pareto.build_front(prob, n_points=8, time_limit_s=15)
fr = ss.get("pareto")
if fr:
    allp = pd.DataFrame(pareto.front_to_records(fr["all"]))
    front = pd.DataFrame(pareto.front_to_records(fr["front"]))
    st.plotly_chart(charts.pareto_scatter(allp, front), width="stretch")
    st.markdown(state.badge("Non-domination vérifiée" if fr["non_domination_verified"]
                            else "Non-domination NON vérifiée",
                            "ok" if fr["non_domination_verified"] else "bad"), unsafe_allow_html=True)
    st.dataframe(front, width="stretch", hide_index=True)
    if fr["diagnostics"].get("note"):
        st.caption(fr["diagnostics"]["note"])
