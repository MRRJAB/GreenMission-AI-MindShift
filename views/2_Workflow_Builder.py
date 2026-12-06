from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.optimization.problem import (PRIORITY_LEVELS, Budgets, build_problem,  # noqa: E402
                                      tasks_from_json, tasks_from_records, tasks_to_json)
from src.ui import state  # noqa: E402

state.page_header("Workflow Builder",
                  "Créer, modifier, importer ou charger un workflow de tâches à confier aux LLM.")
ss = st.session_state
snap, records, _ = state.current_catalog()

COLUMNS = ["task_id", "name", "task_type", "output_tokens", "min_capability", "priority",
           "arrival_s", "deadline_s", "deferrable", "depends_on", "min_context_tokens"]


def tasks_to_df(tasks) -> pd.DataFrame:
    rows = []
    for t in tasks:
        d = t.as_dict()
        d["depends_on"] = ";".join(d["depends_on"])
        rows.append({k: d.get(k) for k in COLUMNS})
    return pd.DataFrame(rows, columns=COLUMNS)


def df_to_tasks(df: pd.DataFrame):
    recs = []
    for r in df.to_dict(orient="records"):
        if not str(r.get("task_id") or "").strip():
            continue
        clean = {}
        for k, v in r.items():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            clean[k] = v
        recs.append(clean)
    return tasks_from_records(recs)


# ---------------------------------------------------------------- sources
st.subheader("1 · Source du workflow")
c1, c2 = st.columns([1, 1])
with c1:
    opts = state.scenario_options()
    name = st.selectbox("Workflows de démonstration (synthétiques)", list(opts))
    if st.button("Charger ce workflow", type="secondary"):
        state.load_scenario_into_state(opts[name])
        st.success(f"Workflow « {name} » chargé.")
        st.rerun()
with c2:
    up = st.file_uploader("Importer un fichier CSV ou JSON", type=["csv", "json"],
                          help="Colonnes / clés : " + ", ".join(COLUMNS)
                               + ". `depends_on` : identifiants séparés par « ; » en CSV.")
    if up is not None and st.button("Importer"):
        try:
            if up.name.lower().endswith(".json"):
                new = tasks_from_json(up.getvalue())
            else:
                new = tasks_from_records(pd.read_csv(io.BytesIO(up.getvalue())).to_dict(orient="records"))
            ss.tasks = new
            ss.synthetic = False
            ss.scenario = {"name": up.name, "disclaimer": "Workflow importé par l'utilisateur."}
            for k in ("last_result", "simulator", "comparison"):
                ss.pop(k, None)
            st.success(f"{len(new)} tâches importées depuis {up.name}.")
            st.rerun()
        except Exception as exc:
            st.error(f"Import refusé : {exc}")

state.synthetic_banner()

# ---------------------------------------------------------------- editor
st.subheader("2 · Tâches")
st.caption("Ajoutez une ligne en bas du tableau, supprimez-en en les sélectionnant puis 🗑. "
           "Cliquez sur **Valider le workflow** pour appliquer les modifications.")
edited = st.data_editor(
    tasks_to_df(ss.tasks), num_rows="dynamic", width="stretch", hide_index=True,
    key=f"editor_{id(ss.tasks)}",
    column_config={
        "task_id": st.column_config.TextColumn("ID", required=True, width="small"),
        "name": st.column_config.TextColumn("Nom", required=True, width="medium"),
        "task_type": st.column_config.SelectboxColumn("Type", options=sorted(C.TASK_TYPES), required=True),
        "output_tokens": st.column_config.NumberColumn("Tokens de sortie", min_value=1, step=50, required=True),
        "min_capability": st.column_config.NumberColumn("Capacité min.", min_value=0, max_value=100, step=1),
        "priority": st.column_config.SelectboxColumn("Priorité", options=list(PRIORITY_LEVELS), required=True),
        "arrival_s": st.column_config.NumberColumn("Arrivée (s)", min_value=0.0),
        "deadline_s": st.column_config.NumberColumn("Délai (s)", min_value=0.0, help="Vide = sans délai"),
        "deferrable": st.column_config.CheckboxColumn("Reportable", help="Décoché = tâche obligatoire"),
        "depends_on": st.column_config.TextColumn("Dépend de", help="IDs séparés par « ; »"),
        "min_context_tokens": st.column_config.NumberColumn("Contexte min. (tokens)", min_value=0),
    },
)

b1, b2, b3 = st.columns([1, 1, 2])
if b1.button("Valider le workflow", type="primary"):
    try:
        new = df_to_tasks(edited)
        ids = [t.task_id for t in new]
        if len(ids) != len(set(ids)):
            raise ValueError("identifiants de tâches en double.")
        if not new:
            raise ValueError("le workflow est vide.")
        ss.tasks = new
        for k in ("last_result", "simulator", "comparison"):
            ss.pop(k, None)
        st.success(f"Workflow validé : {len(new)} tâches.")
        st.rerun()
    except Exception as exc:
        st.error(f"Workflow invalide : {exc}")
b2.download_button("Exporter (JSON)", tasks_to_json(ss.tasks).encode("utf-8"),
                   "workflow.json", "application/json")
b3.download_button("Exporter (CSV)", tasks_to_df(ss.tasks).to_csv(index=False).encode("utf-8-sig"),
                   "workflow.csv", "text/csv")

# ---------------------------------------------------------------- constraints
st.subheader("3 · Contraintes globales")
g1, g2, g3, g4, g5 = st.columns(5)
b = ss.budgets
e = g1.number_input("Budget énergie (Wh)", min_value=0.0, value=float(b.energy_wh or 0.0), step=1.0,
                    help="0 = pas de budget")
c = g2.number_input("Budget carbone (gCO2e)", min_value=0.0, value=float(b.carbon_g or 0.0), step=0.5)
w = g3.number_input("Budget eau (mL)", min_value=0.0, value=float(b.water_ml or 0.0), step=5.0)
conc = g4.number_input("Exécutions simultanées", min_value=1, max_value=20, value=int(ss.concurrency))
k = g5.number_input("k (mode robuste µ + kσ)", min_value=0.0, max_value=3.0, value=float(ss.robust_k), step=0.25)
new_b = Budgets(energy_wh=e or None, carbon_g=c or None, water_ml=w or None)
if (new_b.energy_wh, new_b.carbon_g, new_b.water_ml) != (b.energy_wh, b.carbon_g, b.water_ml) \
        or conc != ss.concurrency or k != ss.robust_k:
    ss.budgets, ss.concurrency, ss.robust_k = new_b, int(conc), float(k)
    for key in ("last_result", "simulator", "comparison"):
        ss.pop(key, None)

models = sorted(r.model for r in records)
ss.unavailable_models = st.multiselect("Modèles indisponibles", models, default=ss.unavailable_models)

# ---------------------------------------------------------------- diagnostics
st.subheader("4 · Diagnostic de faisabilité")
try:
    prob = build_problem(ss.tasks, records, budgets=ss.budgets, concurrency=ss.concurrency,
                         unavailable_models=ss.unavailable_models)
    rows = []
    for i, t in enumerate(prob.tasks):
        js = prob.feasible_models(i)
        rows.append({
            "ID": t.task_id, "Tâche": t.name, "Type": C.TASK_TYPES[t.task_type]["label"],
            "Famille proxy": "oui" if C.TASK_TYPES[t.task_type]["proxy_only"] else "non",
            "Modèles compatibles": len(js),
            "Énergie min. (Wh)": round(min(prob.env[i, j, prob.metric_axis("energy")] for j in js), 4) if js else None,
            "Énergie max. (Wh)": round(max(prob.env[i, j, prob.metric_axis("energy")] for j in js), 4) if js else None,
            "Durée min. (s)": round(min(prob.time_s[i, j] for j in js), 1) if js else None,
            "Obligatoire": "oui" if not t.deferrable else "non",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    msgs = prob.diagnose()
    if msgs:
        for m in msgs:
            st.error(m)
    else:
        st.success("Aucune impossibilité détectée a priori (le solveur reste juge final).")
except Exception as exc:
    st.error(f"Le workflow ne peut pas être évalué : {exc}")
