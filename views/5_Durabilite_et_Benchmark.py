from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.evaluation import benchmark as B  # noqa: E402
from src.ui import state  # noqa: E402
from src.visualization import charts  # noqa: E402

state.page_header("Durabilité & Benchmark",
                  "Les cinq approches sur les mêmes tâches, les mêmes données et les mêmes contraintes.")
ss = st.session_state
snap, records, _ = state.current_catalog()
state.synthetic_banner()

tab_live, tab_official = st.tabs(["Workflow courant", "Expériences officielles (results/)"])

with tab_live:
    use_events = st.checkbox("Inclure l'approche 5 (événements dynamiques du scénario)",
                             value=bool(ss.get("dynamic_events")))
    if st.button("Lancer la comparaison", type="primary") or "comparison" not in ss:
        with st.spinner("Baselines, MILP nominal, MILP robuste, simulation dynamique…"):
            try:
                ss.comparison = B.compare_approaches(
                    ss.tasks, records, ss.budgets, ss.concurrency, robust_k=ss.robust_k,
                    dynamic_events=ss.get("dynamic_events") if use_events else None,
                    time_limit_s=20)
            except Exception as exc:
                st.error(f"Comparaison impossible : {exc}")
    res = ss.get("comparison")
    if res:
        table = res["table"]
        st.dataframe(table, width="stretch", hide_index=True)
        c1, c2, c3 = st.tabs(["Énergie", "Carbone", "Eau"])
        with c1:
            st.plotly_chart(charts.approaches_bar(table, "Énergie (Wh)", "Énergie totale", "Wh"),
                            width="stretch")
        with c2:
            st.plotly_chart(charts.approaches_bar(table, "Carbone (gCO2e)", "Carbone total", "gCO2e"),
                            width="stretch")
        with c3:
            st.plotly_chart(charts.approaches_bar(table, "Eau (mL)", "Eau totale", "mL"),
                            width="stretch")
        st.plotly_chart(charts.reduction_bar(table), width="stretch")
        st.caption("Une réduction n'est affichée que si les deux plans exécutent exactement les mêmes "
                   "tâches. Un plan qui reporte des tâches n'est pas « plus vert » : il fait moins.")
        if not res["robust_table"].empty:
            st.markdown(f"**Nominal vs robuste (k = {ss.robust_k:g})** — que se passe-t-il si les "
                        "consommations atteignent µ + kσ ?")
            st.dataframe(res["robust_table"], width="stretch", hide_index=True)
        if not res["dynamic_table"].empty:
            st.markdown("**Approche 5 — journal des ré-optimisations**")
            st.dataframe(res["dynamic_table"], width="stretch", hide_index=True)

        st.markdown("**Exports**")
        e1, e2, e3 = st.columns(3)
        e1.download_button("Comparaison (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                           "comparaison_approches.csv", "text/csv")
        a3 = res["solutions"]["A3"]
        if a3.feasible:
            e2.download_button("Plan optimal (CSV)", a3.to_frame().to_csv(index=False).encode("utf-8-sig"),
                               "plan_optimal.csv", "text/csv")
        payload = {
            "snapshot": state.current_snapshot_date(),
            "scenario": (ss.get("scenario") or {}).get("name"),
            "synthetic_workflow": bool(ss.get("synthetic", True)),
            "comparison": table.to_dict(orient="records"),
            "robust": res["robust_table"].to_dict(orient="records"),
            "plan_optimal": a3.to_frame().to_dict(orient="records") if a3.feasible else None,
        }
        e3.download_button("Rapport complet (JSON)",
                           json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                           "rapport_greenmission.json", "application/json")

with tab_official:
    R = C.RESULTS_DIR
    meta_p = R / "run_metadata.json"
    if not meta_p.exists():
        st.warning("Aucun résultat officiel : exécutez `python experiments/run_experiments.py`.")
        st.stop()
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    st.caption(f"Généré le {meta['started']} · snapshot {meta['snapshot']} · {meta['n_models']} modèles · "
               f"SciPy {meta['scipy']} · durée {meta['duration_s']} s"
               + (" · **mode rapide**" if meta.get("quick") else ""))
    for name, label in [("budget_30Wh", "Budget énergie 30 Wh"),
                        ("budget_serre_12Wh", "Budget énergie serré 12 Wh"),
                        ("budgets_multiples", "Budgets énergie 16 Wh + eau 40 mL")]:
        p = R / f"exp02_comparaison_{name}.csv"
        if p.exists():
            st.markdown(f"**Scénario NovaDocs — {label}**")
            st.dataframe(pd.read_csv(p), width="stretch", hide_index=True)
    p = R / "exp03_exactitude_milp_vs_exhaustif.csv"
    if p.exists():
        ex = pd.read_csv(p)
        n_ok = (ex["Identiques"] == "oui").sum()
        st.markdown(f"**Exactitude** — MILP et recherche exhaustive identiques sur "
                    f"**{n_ok}/{len(ex)}** cas (valeur optimale et tâches exécutées).")
        st.dataframe(ex, width="stretch", hide_index=True, height=240)
    p = R / "exp04_passage_echelle_agrege.csv"
    if p.exists():
        agg = pd.read_csv(p)
        st.markdown("**Passage à l'échelle** (workflows synthétiques, prix issus du dataset)")
        st.plotly_chart(charts.scaling_lines(agg), width="stretch")
        st.dataframe(agg, width="stretch", hide_index=True)
    pa, pf = R / "exp05_pareto_tous_points.csv", R / "exp05_pareto_front.csv"
    if pa.exists() and pf.exists():
        st.plotly_chart(charts.pareto_scatter(pd.read_csv(pa), pd.read_csv(pf)), width="stretch")
        st.caption(f"Non-domination vérifiée : {meta.get('pareto', {}).get('non_domination_verified')}")
    p = R / "exp01_interpolation_resume_multi_snapshots.csv"
    if p.exists():
        st.markdown("**Validation de l'estimateur environnemental (catégorie masquée)**")
        st.dataframe(pd.read_csv(p), width="stretch", hide_index=True)
