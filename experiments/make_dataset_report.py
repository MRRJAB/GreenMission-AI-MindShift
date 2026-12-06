"""Generate docs/DATASET_REPORT.md from the official dataset (no hand-typed figures)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.data.catalog import build_catalog  # noqa: E402
from src.data.loader import choose_reference_snapshot, get_snapshot, load_raw  # noqa: E402
from src.mathematical_models import capability  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    df, rep = load_raw(C.DATASET_PATH)
    date, cov = choose_reference_snapshot(df)
    snap = get_snapshot(df, date)
    recs, quality = build_catalog(snap)
    d = rep.as_dict()

    per_len = (df.groupby(C.COL_QUERY_LENGTH)[C.COL_DATE]
               .agg(["min", "max", "nunique", "size"]).reset_index())
    per_len.columns = ["Query Length", "Première date", "Dernière date", "Snapshots", "Lignes"]
    per_len["Première date"] = per_len["Première date"].dt.date
    per_len["Dernière date"] = per_len["Dernière date"].dt.date

    miss = []
    for col in C.BENCHMARK_COLUMNS:
        if col in df:
            miss.append({"Benchmark": col,
                         "Manquant (fichier complet)": f"{df[col].isna().mean():.1%}",
                         f"Manquant ({pd.Timestamp(date).date()})": f"{snap[col].isna().mean():.1%}"})
    miss = pd.DataFrame(miss)

    env_cols = [C.COL_ENERGY_MEAN, C.COL_CARBON_MEAN, C.COL_WATER_MEAN, C.COL_TTFT, C.COL_TPS]
    env_miss = pd.DataFrame({"Colonne": env_cols,
                             "Manquant (fichier)": [f"{df[c].isna().mean():.2%}" for c in env_cols],
                             "Manquant (snapshot)": [f"{snap[c].isna().mean():.2%}" for c in env_cols]})

    stats = snap[snap[C.COL_QUERY_LENGTH] == 1000][[C.COL_ENERGY_MEAN, C.COL_CARBON_MEAN,
                                                     C.COL_WATER_MEAN, C.COL_TTFT, C.COL_TPS]]
    desc = stats.describe().T[["count", "min", "50%", "max"]].round(4).reset_index()
    desc.columns = ["Indicateur (1000 tokens)", "n", "min", "médiane", "max"]

    lengths = pd.Series([len(r.lengths) for r in recs]).value_counts().sort_index()
    av = pd.DataFrame(capability.benchmark_availability(recs))
    av["coverage"] = (av["coverage"] * 100).round(0).astype(int).astype(str) + " %"

    text = f"""# Rapport sur le jeu de données

*Généré par `experiments/make_dataset_report.py` à partir de
`{C.DATASET_FILENAME}` (SHA-256 `{d['sha256']}`). Aucun chiffre n'est saisi à la main.*

## Vue d'ensemble

| Caractéristique | Valeur |
|---|---|
| Lignes brutes × colonnes | {d['n_rows_raw']:,} × {d['n_columns']} |
| Lignes après fusion des clés dupliquées | {d['n_rows_clean']:,} |
| Clés (date, modèle, longueur) dupliquées fusionnées | {d['n_duplicate_keys_merged']} |
| Lignes strictement identiques | {d['n_exact_duplicate_rows']} |
| Période | {d['date_min']} → {d['date_max']} ({d['n_snapshots']} snapshots) |
| Modèles / identifiants d'API / fournisseurs | {d['n_models']} / {d['n_api_ids']} / {d['n_companies']} |
| Longueurs de sortie publiées | {', '.join(map(str, d['query_lengths']))} |
| Colonnes entièrement vides | {', '.join(d['all_nan_columns']) or 'aucune'} |

`Query Length` = nombre de tokens **générés en sortie**. `--` = valeur manquante
(convertie en `NaN`, jamais en zéro).

## Disponibilité des longueurs

{md_table(per_len)}

## Snapshot de référence : {pd.Timestamp(date).date()}

Règle : snapshot le plus récent avec ≥ 30 modèles, ≥ 8 benchmarks disponibles et
≥ 90 % de lignes complètes. {len(recs)} modèles, {len(snap)} lignes.

Répartition du nombre de longueurs publiées par modèle :
{", ".join(f"{k} longueur(s) : {v} modèles" for k, v in lengths.items())}.
Un modèle n'est jamais utilisé hors de son intervalle de longueurs publié.

### Valeurs manquantes — impacts et performance

{md_table(env_miss)}

### Statistiques descriptives (1000 tokens)

{md_table(desc)}

### Valeurs manquantes — benchmarks

{md_table(miss)}

### Couverture des benchmarks au snapshot

{md_table(av[['benchmark', 'models_with_value', 'models_total', 'coverage', 'scale']])}

## Correspondance familles de tâches → benchmarks

{md_table(pd.DataFrame(capability.mapping_table()))}
"""
    out = C.DOCS_DIR / "DATASET_REPORT.md"
    out.write_text(text, encoding="utf-8")
    print(f"écrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
