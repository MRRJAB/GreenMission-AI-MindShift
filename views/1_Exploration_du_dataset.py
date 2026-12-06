from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.data.catalog import catalog_to_frame  # noqa: E402
from src.evaluation import benchmark as B  # noqa: E402
from src.mathematical_models import capability  # noqa: E402
from src.ui import state  # noqa: E402
from src.visualization import charts  # noqa: E402

state.page_header("Exploration du dataset",
                  "Ce que contient réellement master_environmental_dataset.csv — et ce qu'il ne contient pas.")
df, report, ref_date, coverage = state.dataset()

# ---------------------------------------------------------------- snapshot choice
st.subheader("Snapshot utilisé par toute l'application")
eligible = coverage[(coverage["n_models"] >= 30)]
dates = [str(pd.Timestamp(d).date()) for d in eligible[C.COL_DATE]]
cur = state.current_snapshot_date()
sel = st.selectbox("Snapshot", dates[::-1], index=dates[::-1].index(cur) if cur in dates else 0,
                   help="Un seul snapshot est utilisé à la fois : les dates ne sont jamais mélangées.")
if sel != cur:
    st.session_state.snapshot_date = sel
    for k in ("last_result", "simulator", "comparison"):
        st.session_state.pop(k, None)
    st.rerun()
st.caption(f"Snapshot de référence par défaut : **{pd.Timestamp(ref_date).date()}** — le plus récent "
           "couvrant ≥ 30 modèles, ≥ 8 benchmarks et ≥ 90 % de lignes complètes.")
snap, records, quality = state.current_catalog()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Chargement & qualité", "Modèles", "Impacts",
                                         "Benchmarks & capacité", "Validation du modèle"])

with tab1:
    d = report.as_dict()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes brutes", f"{d['n_rows_raw']:,}".replace(",", " "))
    c2.metric("Colonnes", d["n_columns"])
    c3.metric("Clés dupliquées fusionnées", d["n_duplicate_keys_merged"],
              help="Lignes partageant (date, modèle, longueur) — toutes hébergées par DeepSeek ; "
                   "fusionnées par moyenne, le nombre de lignes sources est conservé.")
    c4.metric("Longueurs publiées", ", ".join(str(x) for x in d["query_lengths"]))
    st.plotly_chart(charts.timeline_snapshots(coverage), width="stretch")
    st.markdown("**Colonnes entièrement vides** (non utilisées) : "
                + (", ".join(f"`{c}`" for c in d["all_nan_columns"]) or "aucune"))
    st.markdown("**Colonnes texte converties en nombres** : "
                + ", ".join(f"`{c}`" for c in d["text_numeric_columns_parsed"][:12])
                + (" …" if len(d["text_numeric_columns_parsed"]) > 12 else ""))
    st.markdown("`Query Length` = **nombre de tokens générés en sortie** (300 / 1000 / 1500 ; "
                "2000 n'existe qu'entre le 2026-04-13 et le 2026-07-07). Le symbole `--` signifie "
                "« valeur manquante » : il n'est jamais remplacé par zéro.")
    st.markdown("**Qualité par modèle au snapshot**")
    st.dataframe(quality, width="stretch", hide_index=True, height=260)
    st.markdown("**Couverture des snapshots**")
    st.dataframe(coverage.tail(40), width="stretch", hide_index=True, height=260)

with tab2:
    cat = catalog_to_frame(records)
    st.dataframe(cat, width="stretch", hide_index=True, height=480)
    st.download_button("Exporter le catalogue (CSV)", cat.to_csv(index=False).encode("utf-8-sig"),
                       f"catalogue_{state.current_snapshot_date()}.csv", "text/csv")

with tab3:
    metric_choice = st.radio("Indicateur", ["Énergie", "Carbone", "Eau"], horizontal=True)
    col, unit = {"Énergie": (C.COL_ENERGY_MEAN, "Wh"),
                 "Carbone": (C.COL_CARBON_MEAN, "gCO2e"),
                 "Eau": (C.COL_WATER_MEAN, "mL")}[metric_choice]
    models = sorted(snap[C.COL_MODEL].unique())
    default = [m for m in ["GPT-5 (high)", "GPT-5 mini (high)", "Gemini 2.5 Flash (Vertex)",
                           "Claude 4.5 Haiku", "Llama 4 Maverick", "DeepSeek-V3.2"] if m in models][:5] or models[:4]
    pick = st.multiselect("Modèles (8 au plus)", models, default=default, max_selections=8)
    if pick:
        st.plotly_chart(charts.energy_vs_length(snap, pick, col, unit), width="stretch")
    length = st.select_slider("Longueur de sortie", sorted(snap[C.COL_QUERY_LENGTH].unique()), value=1000)
    st.plotly_chart(charts.impact_vs_capability(snap, int(length), col, unit), width="stretch")
    st.caption("Chaque point est une valeur publiée. Aucune valeur n'est interpolée sur ces graphiques.")

with tab4:
    av = pd.DataFrame(capability.benchmark_availability(records))
    st.plotly_chart(charts.coverage_bar(av, "benchmark", "coverage",
                                        "Part des modèles disposant de chaque benchmark"),
                    width="stretch")
    st.markdown("**Correspondance famille de tâches → benchmarks**")
    st.dataframe(pd.DataFrame(capability.mapping_table()), width="stretch", hide_index=True)
    st.warning("Un score de benchmark n'est **pas** une probabilité de réussite d'une requête. "
               "Les familles « proxy » (traduction, rédaction, général) n'ont aucun benchmark dédié "
               "dans le dataset : leur score est construit sur des benchmarks apparentés et signalé.")

with tab5:
    st.markdown("**Relations physiques vérifiées dans le dataset (snapshot courant)**")
    st.dataframe(B.physical_identity_study(snap), width="stretch", hide_index=True)
    st.markdown("**Validation de l'estimation entre catégories** — on masque la catégorie du milieu "
                "(1000 tokens), on la prédit à partir de 300 et 1500, et on compare à la valeur publiée.")
    raw, summ = B.interpolation_study(records)
    st.dataframe(summ, width="stretch", hide_index=True)
    if not raw.empty:
        st.plotly_chart(charts.error_histogram(raw), width="stretch")
    multi = C.RESULTS_DIR / "exp01_interpolation_resume_multi_snapshots.csv"
    if multi.exists():
        st.markdown("**Même validation sur plusieurs snapshots** (fichier produit par "
                    "`experiments/run_experiments.py`)")
        st.dataframe(pd.read_csv(multi), width="stretch", hide_index=True)
    st.caption("Les longueurs publiées sont utilisées telles quelles. Entre deux catégories, "
               "l'estimateur par défaut est le modèle physique calibré ; au-delà de l'intervalle "
               "publié, la valeur est bornée et signalée « hors intervalle » — aucune extrapolation silencieuse.")
