from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.evaluation.benchmark import apply_event  # noqa: E402
from src.optimization.problem import PRIORITY_LEVELS, Task  # noqa: E402
from src.simulation.dynamic import DynamicSimulator  # noqa: E402
from src.ui import state  # noqa: E402
from src.visualization import charts  # noqa: E402

state.page_header("Simulation dynamique",
                  "Le temps avance, des événements surviennent : le plan est ré-optimisé sans "
                  "jamais toucher aux tâches terminées ou en cours.")
ss = st.session_state
snap, records, _ = state.current_catalog()
state.synthetic_banner()


def new_sim() -> DynamicSimulator:
    sim = DynamicSimulator(ss.tasks, records, ss.budgets, concurrency=ss.concurrency,
                           time_limit_s=20)
    sim.start()
    for m in ss.unavailable_models:
        sim.set_model_unavailable(m)
    ss.event_cursor = 0
    return sim


if "simulator" not in ss:
    with st.spinner("Plan initial…"):
        ss.simulator = new_sim()
sim: DynamicSimulator = ss.simulator


def run(fn, *args):
    try:
        with st.spinner("Ré-optimisation…"):
            fn(*args)
    except Exception as exc:
        st.error(f"Événement refusé : {exc}")


# ---------------------------------------------------------------- controls
left, right = st.columns([1, 2])
with left:
    st.subheader("Événements")
    events = ss.get("dynamic_events") or []
    cur = ss.get("event_cursor", 0)
    if events:
        if cur < len(events):
            ev = events[cur]
            if st.button(f"▶ Scénario {cur + 1}/{len(events)} : {ev.get('label', ev['kind'])}",
                         type="primary", width="stretch"):
                run(apply_event, sim, ev)
                ss.event_cursor = cur + 1
                st.rerun()
        else:
            st.success("Tous les événements du scénario ont été joués.")
    if st.button("↺ Réinitialiser la simulation", width="stretch"):
        ss.simulator = new_sim()
        st.rerun()

    with st.expander("⏩ Avancer le temps / terminer", expanded=False):
        sec = st.number_input("Secondes", 1.0, 3600.0, 30.0, 5.0)
        a1, a2 = st.columns(2)
        if a1.button("Avancer"):
            run(sim.advance, sec); st.rerun()
        if a2.button("Terminer la prochaine"):
            run(sim.complete_next); st.rerun()

    with st.expander("🚨 Nouvelle tâche (urgente ou non)"):
        with st.form("new_task"):
            tid = st.text_input("ID", f"N{len(sim.tasks) + 1:02d}")
            nm = st.text_input("Nom", "Demande urgente")
            tt = st.selectbox("Type", sorted(C.TASK_TYPES), index=sorted(C.TASK_TYPES).index("writing"))
            tok = st.number_input("Tokens de sortie", 1, 5000, 1000, 50)
            cap = st.number_input("Capacité min.", 0.0, 100.0, 50.0, 1.0)
            pr = st.selectbox("Priorité", list(PRIORITY_LEVELS), index=0)
            dl = st.number_input("Délai relatif (s, 0 = aucun)", 0.0, 10000.0, 300.0, 10.0)
            mand = st.checkbox("Obligatoire", True)
            if st.form_submit_button("Ajouter et ré-optimiser"):
                try:
                    t = Task(task_id=tid, name=nm, task_type=tt, output_tokens=int(tok),
                             min_capability=cap, priority=pr, arrival_s=sim.now_s,
                             deadline_s=(sim.now_s + dl) if dl else None, deferrable=not mand)
                    run(sim.add_task, t); st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with st.expander("💰 Budget"):
        metric = st.selectbox("Indicateur", C.ENV_METRICS, format_func=lambda m: C.ENV_LABELS[m])
        cur_lim = sim.budgets.limit(metric)
        val = st.number_input(f"Nouveau budget ({C.ENV_UNITS[metric]}, 0 = aucun)", 0.0, 1e6,
                              float(cur_lim or 0.0), 0.5)
        if st.button("Appliquer le budget"):
            run(sim.set_budget, metric, val or None); st.rerun()

    with st.expander("🔌 Disponibilité d'un modèle"):
        used = sorted({p.model for p in sim.plan.executed if p.model}) if sim.plan else []
        m = st.selectbox("Modèle", used + sorted(set(r.model for r in records) - set(used)))
        u1, u2 = st.columns(2)
        if u1.button("Rendre indisponible"):
            run(sim.set_model_unavailable, m, True); st.rerun()
        if u2.button("Rétablir"):
            run(sim.set_model_unavailable, m, False); st.rerun()

    with st.expander("🎯 Délai / qualité d'une tâche"):
        pend = [t for t in sim.tasks if sim.state_of(t) in ("pending", "deferred")]
        if pend:
            tsel = st.selectbox("Tâche", pend)
            t = sim.tasks[tsel]
            nd = st.number_input("Nouveau délai absolu (s, 0 = aucun)", 0.0, 1e5,
                                 float(t.deadline_s or 0.0), 10.0)
            nq = st.number_input("Nouvelle capacité min.", 0.0, 100.0, float(t.min_capability), 1.0)
            q1, q2 = st.columns(2)
            if q1.button("Changer le délai"):
                run(sim.set_deadline, tsel, nd or None); st.rerun()
            if q2.button("Changer la qualité"):
                run(sim.set_quality, tsel, nq); st.rerun()
        else:
            st.caption("Aucune tâche modifiable.")

# ---------------------------------------------------------------- state
with right:
    last = sim.history[-1]
    st.subheader(f"t = {sim.now_s:.1f} s — {last.kind}")
    st.markdown(state.badge(f"Plan : {sim.plan.status}",
                            "ok" if sim.plan.status == "OPTIMAL" else "warn"), unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    s3, s4 = st.columns(2)
    s1.metric("Dépensée (Wh)", f"{last.spent['energy']:.2f}", help="Énergie des tâches terminées")
    s2.metric("Engagée (Wh)", f"{last.committed['energy']:.2f}", help="Énergie des tâches en cours (gelées)")
    s3.metric("Planifiée (Wh)", f"{sim.plan.total_energy_wh:.2f}", help="Énergie totale du plan courant")
    s4.metric("Décalée (Wh)", f"{last.shifted['energy']:.2f}", help="Énergie des tâches mises en file d'attente : décalée, pas économisée")
    lim = sim.budgets.limit("energy")
    if lim is not None:
        st.plotly_chart(charts.budget_meter("Budget énergie (fenêtre complète)",
                                            sim.plan.total_energy_wh, lim, "Wh"),
                        width="stretch")
    st.plotly_chart(charts.gantt(sim.timeline(), color_by="État", title="Planning courant",
                                 now_s=sim.now_s), width="stretch")
    st.markdown(last.explanation)
    if not last.diff.empty:
        st.markdown("**Ce qui a changé**")
        st.dataframe(last.diff, width="stretch", hide_index=True)
    q = sim.queue()
    if q:
        st.markdown("**File d'attente (tâches reportées)**")
        st.dataframe(pd.DataFrame(q), width="stretch", hide_index=True)
    a = sim.audit()
    st.markdown(state.badge("Audit : toutes les contraintes respectées" if a.satisfied
                            else "Audit : contrainte violée", "ok" if a.satisfied else "bad"),
                unsafe_allow_html=True)
    with st.expander("Détail de l'audit"):
        st.dataframe(pd.DataFrame(a.details), width="stretch", hide_index=True)

st.subheader("Historique des ré-optimisations")
st.dataframe(pd.DataFrame([e.summary() for e in sim.history]), width="stretch", hide_index=True)
