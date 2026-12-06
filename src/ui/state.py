"""Shared Streamlit state: cached data, the current workflow, page chrome."""

from __future__ import annotations

import copy

import pandas as pd
import streamlit as st

from .. import config as C
from ..data.catalog import build_catalog
from ..data.loader import choose_reference_snapshot, get_snapshot, load_raw, snapshot_coverage
from ..optimization.problem import Budgets
from ..simulation.scenarios import list_scenarios, load_scenario

DEFAULT_SCENARIO = "novadocs_multiagent.json"


@st.cache_resource(show_spinner="Chargement du dataset officiel…")
def dataset():
    df, report = load_raw(C.DATASET_PATH)
    date, coverage = choose_reference_snapshot(df)
    return df, report, date, coverage


@st.cache_resource(show_spinner="Construction du catalogue de modèles…")
def catalog_for(date_str: str):
    df, *_ = dataset()
    snap = get_snapshot(df, pd.Timestamp(date_str))
    records, quality = build_catalog(snap)
    return snap, records, quality


def current_snapshot_date() -> str:
    _, _, ref_date, _ = dataset()
    return st.session_state.get("snapshot_date", str(pd.Timestamp(ref_date).date()))


def current_catalog():
    snap, records, quality = catalog_for(current_snapshot_date())
    return snap, records, quality


def init_state() -> None:
    ss = st.session_state
    if "tasks" not in ss:
        sc = load_scenario(DEFAULT_SCENARIO)
        ss.tasks = copy.deepcopy(sc["tasks"])
        ss.scenario = sc
        ss.budgets = copy.deepcopy(sc["budgets"])
        ss.concurrency = sc["concurrency"]
        ss.robust_k = sc["robust_k"]
        ss.dynamic_events = sc["dynamic_events"]
        ss.synthetic = True
    ss.setdefault("estimation_method", "physical")
    ss.setdefault("unavailable_models", [])


def load_scenario_into_state(path) -> None:
    sc = load_scenario(path)
    ss = st.session_state
    ss.tasks = copy.deepcopy(sc["tasks"])
    ss.scenario = sc
    ss.budgets = copy.deepcopy(sc["budgets"])
    ss.concurrency = sc["concurrency"]
    ss.robust_k = sc["robust_k"]
    ss.dynamic_events = sc["dynamic_events"]
    ss.synthetic = True
    for k in ("last_result", "simulator", "comparison"):
        ss.pop(k, None)


def scenario_options() -> dict[str, str]:
    out = {}
    for p in list_scenarios():
        try:
            out[load_scenario(p)["name"]] = str(p)
        except Exception:  # a malformed file must not break the UI
            continue
    return out


CSS = f"""
<style>
.block-container {{padding-top: 2.2rem; max-width: 1280px;}}
h1, h2, h3 {{color: {C.BRAND['ink']}; letter-spacing: -0.01em;}}
.gm-hero {{background: linear-gradient(120deg, {C.BRAND['primary_dark']} 0%, {C.BRAND['primary']} 70%);
  color: #fff; padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1.2rem;}}
.gm-hero h1 {{color: #fff; margin: 0; font-size: 1.9rem;}}
.gm-hero p {{color: #DDF2EB; margin: .3rem 0 0 0;}}
.gm-badge {{display:inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .78rem;
  font-weight: 600; margin-right: .35rem; border: 1px solid transparent;}}
.gm-ok {{background:#E5F3E6; color:{C.BRAND['ok']}; border-color:#BFE0C1;}}
.gm-bad {{background:#F8E6E3; color:{C.BRAND['danger']}; border-color:#EBC3BC;}}
.gm-warn {{background:#FBF0E1; color:{C.BRAND['warning']}; border-color:#EED4AE;}}
.gm-info {{background:#E6F4EF; color:{C.BRAND['primary_dark']}; border-color:#B7E0D2;}}
.gm-note {{font-size:.86rem; color:{C.BRAND['muted']};}}
div[data-testid="stMetric"] {{background:{C.BRAND['surface']}; border:1px solid #E3EBE8;
  border-radius:12px; padding:.7rem .9rem;}}
div[data-testid="stMetricValue"] {{font-size:1.45rem;}}
div[data-testid="stMetricLabel"] p {{color:{C.BRAND['muted']}; font-size:.82rem;}}
</style>
"""


def page_header(title: str, subtitle: str) -> None:
    st.set_page_config(page_title=title if title == C.BRAND["name"] else f"{title} · GreenMission AI", page_icon="🌿", layout="wide")  # allowed per page since Streamlit 1.4x
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    st.markdown(f'<div class="gm-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(f"### 🌿 {C.BRAND['name']}")
        st.caption(C.BRAND["tagline"])
        _, report, ref_date, _ = dataset()
        st.markdown(
            f"**Snapshot de référence :** {current_snapshot_date()}  \n"
            f"**Dataset :** {report.n_rows_raw:,} lignes · {report.n_snapshots} snapshots".replace(",", " ")
        )
        st.caption("Toutes les caractéristiques des LLM proviennent de "
                   "`master_environmental_dataset.csv`. Les workflows de démonstration "
                   "sont synthétiques.")


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="gm-badge gm-{kind}">{text}</span>'


def synthetic_banner() -> None:
    sc = st.session_state.get("scenario")
    if st.session_state.get("synthetic", True) and sc:
        st.info(f"**Scénario synthétique — {sc['name']}.** {sc['disclaimer']}", icon="🧪")


def budgets_from_inputs(energy, carbon, water, consumed: Budgets | None = None) -> Budgets:
    return Budgets(energy_wh=energy or None, carbon_g=carbon or None, water_ml=water or None)
