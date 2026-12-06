"""GreenMission AI — point d'entrée Streamlit.

Lancement :  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="GreenMission AI", page_icon="🌿", layout="wide")

nav = st.navigation({
    "Vue d'ensemble": [
        st.Page("views/0_Dashboard.py", title="Dashboard", icon="🏠", default=True),
        st.Page("views/1_Exploration_du_dataset.py", title="Exploration du dataset", icon="📊"),
    ],
    "Décider": [
        st.Page("views/2_Workflow_Builder.py", title="Workflow Builder", icon="🧩"),
        st.Page("views/3_Moteur_d_optimisation.py", title="Moteur d'optimisation", icon="⚙️"),
        st.Page("views/4_Simulation_dynamique.py", title="Simulation dynamique", icon="⏱️"),
    ],
    "Prouver": [
        st.Page("views/5_Durabilite_et_Benchmark.py", title="Durabilité & Benchmark", icon="🌍"),
    ],
})
nav.run()
