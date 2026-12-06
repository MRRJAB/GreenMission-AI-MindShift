"""Plotly figures used by the Streamlit pages and the reports.

Conventions (applied everywhere):
* one y-axis per chart, never two scales;
* categorical colours are taken in a fixed order and follow the *entity*
  (an approach, a model, a priority), never its rank;
* magnitude uses a single green ramp (light -> dark);
* status colours (respected / violated) are always paired with a text label;
* thin marks, recessive grid, hover tooltip on every mark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .. import config as C

# Validated categorical order (reference palette, light mode).
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
               "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL_GREEN = ["#E6F4EF", "#B7E0D2", "#7FC8B0", "#3FA88A", "#0E7C66", "#075245"]
STATUS = {"ok": C.BRAND["ok"], "bad": C.BRAND["danger"], "warn": C.BRAND["warning"]}
INK = C.BRAND["ink"]
MUTED = C.BRAND["muted"]
GRID = "#E3EBE8"

APPROACH_COLORS = {
    "Baseline 1 — Always Powerful": CATEGORICAL[0],
    "Baseline 2 — Greedy": CATEGORICAL[1],
    "Approche 3 — Optimisation globale": CATEGORICAL[2],
    "Approche 4": CATEGORICAL[3],
    "Approche 5 — Optimisation dynamique": CATEGORICAL[6],
}
PRIORITY_COLORS = {"critical": CATEGORICAL[7], "high": CATEGORICAL[1],
                   "normal": CATEGORICAL[0], "low": "#9AA9A5"}
STATE_COLORS = {"done": "#9AA9A5", "running": CATEGORICAL[3],
                "pending": CATEGORICAL[2], "deferred": CATEGORICAL[7]}
STATE_LABELS = {"done": "terminée", "running": "en cours",
                "pending": "planifiée", "deferred": "en file d'attente"}


def approach_color(name: str) -> str:
    for key, col in APPROACH_COLORS.items():
        if name.startswith(key):
            return col
    return MUTED


def _layout(fig: go.Figure, title: str | None = None, height: int = 380,
            xtitle: str | None = None, ytitle: str | None = None,
            legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left") if title else None,
        height=height, margin=dict(l=10, r=10, t=48 if title else 16, b=10 if not legend else (100 if xtitle else 50)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.25 if xtitle else -0.12, xanchor="left", x=0,
                    font=dict(size=11, color=MUTED)),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor=GRID),
        bargap=0.35,
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zeroline=False, linecolor=GRID,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False, linecolor=GRID,
                     tickfont=dict(color=MUTED))
    return fig


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #

def approaches_bar(table: pd.DataFrame, metric_col: str, title: str,
                   unit: str = "") -> go.Figure:
    """Horizontal bars, one per approach, with a label that names the status."""
    d = table.copy()
    d = d[pd.to_numeric(d[metric_col], errors="coerce").notna()]
    names = d["Approche"].tolist()[::-1]
    vals = d[metric_col].astype(float).tolist()[::-1]
    oks = d["Contraintes respectées"].tolist()[::-1]
    fig = go.Figure(go.Bar(
        y=names, x=vals, orientation="h",
        marker=dict(color=[approach_color(n) for n in names], line=dict(width=0)),
        text=[f"{v:,.2f} {unit}  ·  {'✓ contraintes OK' if ok == 'oui' else '✗ contrainte violée'}"
              for v, ok in zip(vals, oks)],
        textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=11),
        hovertemplate="%{y}<br>%{x:,.4f} " + unit + "<extra></extra>",
    ))
    _layout(fig, title, height=90 + 46 * len(names), legend=False)
    fig.update_xaxes(range=[0, max(vals + [1e-9]) * 2.1])
    return fig


def reduction_bar(table: pd.DataFrame) -> go.Figure:
    """Grouped bars of the reductions vs Baseline 1, comparable rows only."""
    d = table.copy()
    cols = [("Réduction énergie vs B1 (%)", "Énergie"),
            ("Réduction carbone vs B1 (%)", "Carbone"),
            ("Réduction eau vs B1 (%)", "Eau")]
    fig = go.Figure()
    for k, (col, lab) in enumerate(cols):
        v = pd.to_numeric(d[col], errors="coerce")
        keep = v.notna() & (d["Approche"] != "Baseline 1 — Always Powerful")
        fig.add_trace(go.Bar(
            x=d.loc[keep, "Approche"], y=v[keep], name=lab,
            marker=dict(color=SEQUENTIAL_GREEN[2 + k * 1 + (k > 0)], line=dict(width=0)),
            hovertemplate="%{x}<br>" + lab + " : %{y:.1f} %<extra></extra>",
        ))
    _layout(fig, "Réduction d'impact par rapport à « Always Powerful » (tâches identiques)",
            ytitle="Réduction (%)")
    fig.update_layout(barmode="group")
    return fig


def _front_2d(df: pd.DataFrame) -> pd.DataFrame:
    """Points not dominated on (energy min, capability max) alone."""
    keep = []
    for i, r in df.iterrows():
        dominated = ((df["Énergie (Wh)"] <= r["Énergie (Wh)"] + 1e-9)
                     & (df["Capacité pondérée"] >= r["Capacité pondérée"] - 1e-9)
                     & ((df["Énergie (Wh)"] < r["Énergie (Wh)"] - 1e-9)
                        | (df["Capacité pondérée"] > r["Capacité pondérée"] + 1e-9))).any()
        if not dominated:
            keep.append(i)
    return df.loc[keep].sort_values("Énergie (Wh)")


def pareto_scatter(all_points: pd.DataFrame, front: pd.DataFrame) -> go.Figure:
    """Energy (x) vs weighted capability (y).

    ``front`` is the 3-criteria front (energy, capability, makespan).  Only its
    points that are also non-dominated in this 2-D view are joined by a line;
    the others are kept as diamonds - they are on the front *because of* their
    shorter makespan, which this plane cannot show.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=all_points["Énergie (Wh)"], y=all_points["Capacité pondérée"],
        mode="markers", name="Solutions évaluées",
        marker=dict(size=9, color="#B8C7C3", line=dict(width=2, color="white")),
        text=all_points["Stratégie"],
        hovertemplate="%{text}<br>%{x:.3f} Wh · capacité %{y:.2f}<extra></extra>",
    ))
    f2 = _front_2d(front)
    others = front.drop(index=f2.index)

    def labels(df):
        return [s if not s.startswith("ε") else "" for s in df["Stratégie"]]

    fig.add_trace(go.Scatter(
        x=f2["Énergie (Wh)"], y=f2["Capacité pondérée"], mode="lines+markers+text",
        name="Front énergie / capacité",
        line=dict(color=C.BRAND["primary"], width=2),
        marker=dict(size=10, color=C.BRAND["primary"], line=dict(width=2, color="white")),
        text=labels(f2),
        textposition=["bottom right" if k == 0 else "top left" for k in range(len(f2))],
        textfont=dict(size=11, color=INK),
        customdata=np.stack([f2["Stratégie"], f2["Temps total (s)"]], axis=-1),
        hovertemplate="%{customdata[0]}<br>%{x:.3f} Wh · capacité %{y:.2f}"
                      "<br>temps total %{customdata[1]:.1f} s<extra></extra>",
    ))
    if not others.empty:
        fig.add_trace(go.Scatter(
            x=others["Énergie (Wh)"], y=others["Capacité pondérée"], mode="markers+text",
            name="Non dominé grâce au temps total",
            marker=dict(size=11, symbol="diamond", color=CATEGORICAL[1],
                        line=dict(width=2, color="white")),
            text=labels(others), textposition="bottom center",
            textfont=dict(size=11, color=INK),
            customdata=np.stack([others["Stratégie"], others["Temps total (s)"]], axis=-1),
            hovertemplate="%{customdata[0]}<br>%{x:.3f} Wh · capacité %{y:.2f}"
                          "<br>temps total %{customdata[1]:.1f} s<extra></extra>",
        ))
    fig = _layout(fig, "Compromis énergie / capacité", height=440,
                  xtitle="Énergie totale (Wh)", ytitle="Capacité pondérée (proxy benchmark)")
    fig.update_layout(margin=dict(l=10, r=30, t=60, b=10))
    return fig


# --------------------------------------------------------------------------- #
# Schedules
# --------------------------------------------------------------------------- #

def gantt(frame: pd.DataFrame, color_by: str = "Priorité", title: str = "Planning d'exécution",
          now_s: float | None = None) -> go.Figure:
    """Timeline per LLM.  ``frame`` is ``Solution.to_frame()`` or ``DynamicSimulator.timeline()``."""
    d = frame.copy()
    llm_col = "LLM sélectionné" if "LLM sélectionné" in d else "LLM"
    d = d[d["Début (s)"].notna()]
    fig = go.Figure()
    if d.empty:
        return _layout(fig, title + " — aucune tâche planifiée")
    if color_by == "État":
        palette, labels = STATE_COLORS, STATE_LABELS
    else:
        palette, labels = PRIORITY_COLORS, {k: k for k in PRIORITY_COLORS}
    for key, col in palette.items():
        sub = d[d[color_by] == key]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            y=sub[llm_col], x=sub["Fin (s)"] - sub["Début (s)"], base=sub["Début (s)"],
            orientation="h", name=labels.get(key, key),
            marker=dict(color=col, line=dict(color="white", width=2)),
            text=sub["ID"], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white", size=11),
            customdata=np.stack([sub["Tâche"], sub["Début (s)"], sub["Fin (s)"]], axis=-1),
            hovertemplate="<b>%{text}</b> %{customdata[0]}<br>%{y}<br>"
                          "%{customdata[1]:.1f} s → %{customdata[2]:.1f} s<extra></extra>",
        ))
    if now_s is not None:
        fig.add_vline(x=now_s, line=dict(color=INK, width=1.5, dash="dot"),
                      annotation_text=f"maintenant (t = {now_s:.0f} s)",
                      annotation_position="bottom right",
                      annotation_font=dict(size=11, color=INK))
    n = d[llm_col].nunique()
    _layout(fig, title, height=max(240, 110 + 42 * n), xtitle="Temps (s)")
    fig.update_layout(barmode="overlay", bargap=0.3,
                      legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="left", x=0))
    fig.update_yaxes(autorange="reversed")
    return fig


# --------------------------------------------------------------------------- #
# Dataset exploration
# --------------------------------------------------------------------------- #

def energy_vs_length(snapshot: pd.DataFrame, models: list[str],
                     metric_col: str, unit: str) -> go.Figure:
    fig = go.Figure()
    for k, m in enumerate(models[:8]):
        sub = snapshot[snapshot[C.COL_MODEL] == m].sort_values(C.COL_QUERY_LENGTH)
        fig.add_trace(go.Scatter(
            x=sub[C.COL_QUERY_LENGTH], y=sub[metric_col], mode="lines+markers", name=m,
            line=dict(color=CATEGORICAL[k], width=2),
            marker=dict(size=8, line=dict(width=2, color="white")),
            hovertemplate=m + "<br>%{x} tokens → %{y:.4f} " + unit + "<extra></extra>",
        ))
    return _layout(fig, f"{metric_col} selon la longueur de sortie (points publiés)",
                   xtitle="Tokens de sortie (Query Length)", ytitle=unit, height=400)


def impact_vs_capability(snapshot: pd.DataFrame, length: int, metric_col: str,
                         unit: str, cap_col: str = C.COL_AA_INDEX) -> go.Figure:
    d = snapshot[(snapshot[C.COL_QUERY_LENGTH] == length)].dropna(subset=[cap_col, metric_col])
    companies = sorted(d[C.COL_COMPANY].dropna().unique())
    fig = go.Figure()
    for k, comp in enumerate(companies):
        sub = d[d[C.COL_COMPANY] == comp]
        fig.add_trace(go.Scatter(
            x=sub[metric_col], y=sub[cap_col], mode="markers", name=comp,
            marker=dict(size=10, color=CATEGORICAL[k % 8] if k < 8 else MUTED,
                        line=dict(width=2, color="white")),
            text=sub[C.COL_MODEL],
            hovertemplate="%{text}<br>%{x:.4f} " + unit + " · indice %{y:.1f}<extra></extra>",
        ))
    fig.update_xaxes(type="log")
    return _layout(fig, f"Impact vs capacité générale ({length} tokens, échelle log)",
                   xtitle=f"{metric_col} (log)", ytitle=cap_col, height=430)


def coverage_bar(cov: pd.DataFrame, label_col: str, value_col: str, title: str) -> go.Figure:
    d = cov.sort_values(value_col)
    fig = go.Figure(go.Bar(
        y=d[label_col], x=d[value_col] * 100, orientation="h",
        marker=dict(color=C.BRAND["primary"], line=dict(width=0)),
        hovertemplate="%{y}<br>%{x:.0f} %<extra></extra>",
    ))
    _layout(fig, title, height=max(260, 24 * len(d) + 80), xtitle="% des modèles", legend=False)
    fig.update_xaxes(range=[0, 105])
    return fig


def timeline_snapshots(cov: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=cov[C.COL_DATE], y=cov["n_models"], mode="lines",
        line=dict(color=C.BRAND["primary"], width=2), name="Modèles",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y} modèles<extra></extra>",
    ))
    return _layout(fig, "Nombre de modèles par snapshot", ytitle="Modèles", height=280, legend=False)


def error_histogram(raw: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for k, (method, lab) in enumerate((("linear", "Interpolation linéaire"),
                                       ("physical", "Modèle physique calibré"))):
        col = f"{method}_energy_rel_err_pct"
        if col not in raw:
            continue
        fig.add_trace(go.Histogram(
            x=raw[col].clip(-100, 200), name=lab, opacity=0.75, nbinsx=40,
            marker=dict(color=CATEGORICAL[k], line=dict(color="white", width=1)),
            hovertemplate=lab + "<br>%{x:.0f} % : %{y} points<extra></extra>",
        ))
    fig.update_layout(barmode="overlay")
    return _layout(fig, "Erreur relative sur la catégorie masquée (énergie)",
                   xtitle="Erreur relative (%) — bornée à [−100, 200]", ytitle="Points")


# --------------------------------------------------------------------------- #
# Scalability & budgets
# --------------------------------------------------------------------------- #

def scaling_lines(agg: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    order = ["Baseline 1 — Always Powerful", "Baseline 2 — Greedy",
             "MILP + règle de liste", "MILP + ordonnancement exact"]
    cols = [CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[3], CATEGORICAL[2]]
    for m, col in zip(order, cols):
        sub = agg[agg["Méthode"] == m].sort_values("Tâches")
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["Tâches"], y=sub["temps_moyen_s"].clip(lower=1e-5), mode="lines+markers",
            name=m, line=dict(color=col, width=2), marker=dict(size=8, line=dict(width=2, color="white")),
            hovertemplate=m + "<br>%{x} tâches : %{y:.4f} s<extra></extra>",
        ))
    fig.update_yaxes(type="log")
    return _layout(fig, "Temps de calcul moyen selon la taille du workflow",
                   xtitle="Nombre de tâches", ytitle="Temps (s, log)")


def budget_meter(label: str, used: float, limit: float | None, unit: str) -> go.Figure:
    """Single horizontal meter; status is written as text, not colour alone.

    The status text sits above the bar (left-aligned annotation) so it is never
    clipped when the chart is rendered in a narrow column.
    """
    lim = limit if limit else max(used, 1e-9)
    ok = limit is None or used <= limit + 1e-9
    status = (f"{label} : {used:.2f} / {limit:.2f} {unit} — "
              f"{'dans le budget' if ok else 'BUDGET DÉPASSÉ'}"
              if limit else f"{label} : {used:.2f} {unit} (aucun budget)")
    fig = go.Figure(go.Bar(
        x=[used], y=[""], orientation="h",
        marker=dict(color=STATUS["ok"] if ok else STATUS["bad"], line=dict(width=0)),
        hovertemplate=status + "<extra></extra>",
    ))
    if limit:
        fig.add_vline(x=limit, line=dict(color=INK, width=1.5, dash="dot"))
    _layout(fig, None, height=96, legend=False)
    fig.add_annotation(text=status, xref="paper", yref="paper", x=0, y=1.0,
                       xanchor="left", yanchor="bottom", showarrow=False,
                       font=dict(size=12, color=INK))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(range=[0, max(lim, used) * 1.15], showgrid=False)
    fig.update_yaxes(showgrid=False, showticklabels=False)
    return fig
