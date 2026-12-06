"""Collect every figure shown in the slide deck from results/ and the dataset.

    python docs/presentation/export_deck_data.py   ->  docs/presentation/deck_data.json
Then:  node docs/presentation/build_deck.js
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.data.loader import choose_reference_snapshot, get_snapshot, load_raw  # noqa: E402

R = C.RESULTS_DIR


def main() -> None:
    df, rep = load_raw(C.DATASET_PATH)
    date, _ = choose_reference_snapshot(df)
    snap = get_snapshot(df, date)
    s1000 = snap[snap[C.COL_QUERY_LENGTH] == 1000]
    e = s1000[C.COL_ENERGY_MEAN]
    meta = json.loads((R / "run_metadata.json").read_text(encoding="utf-8"))

    def table(name):
        return pd.read_csv(R / f"{name}.csv")

    def recs(df):  # NaN -> null (valid JSON)
        return json.loads(df.to_json(orient="records", force_ascii=False))

    c30 = table("exp02_comparaison_budget_30Wh")
    c12 = table("exp02_comparaison_budget_serre_12Wh")
    dyn = table("exp02_dynamique_budget_30Wh")
    pf = table("exp05_pareto_front")
    pa = table("exp05_pareto_tous_points")
    sc = table("exp04_passage_echelle_agrege")
    interp = table("exp01_interpolation_resume_multi_snapshots")
    ex = table("exp03_exactitude_milp_vs_exhaustif")
    plan12 = table("exp02_plan_global_budget_serre_12Wh")

    data = {
        "snapshot": meta["snapshot"],
        "n_models": meta["n_models"],
        "dataset": {"rows": rep.n_rows_raw, "cols": rep.n_columns, "snapshots": rep.n_snapshots,
                    "models": rep.n_models, "companies": rep.n_companies,
                    "dup_merged": rep.n_duplicate_keys_merged},
        "energy_1000": {"min": float(e.min()), "max": float(e.max()),
                        "min_model": s1000.loc[e.idxmin(), C.COL_MODEL],
                        "max_model": s1000.loc[e.idxmax(), C.COL_MODEL],
                        "ratio": float(e.max() / e.min())},
        "c30": recs(c30),
        "c12": recs(c12),
        "dynamic": recs(dyn),
        "pareto_front": recs(pf),
        "pareto_all": recs(pa),
        "scaling": recs(sc),
        "interp": recs(interp),
        "exact": {"n": int(len(ex)), "ok": int((ex["Identiques"] == "oui").sum()),
                  "max_comb": int(ex["Combinaisons énumérées"].max())},
        "deferred_12": recs(plan12.loc[plan12["Statut"] == "Reportée", ["ID", "Tâche", "Priorité"]]),
        "pareto_verified": meta["pareto"]["non_domination_verified"],
    }
    out = Path(__file__).with_name("deck_data.json")
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("écrit :", out)


if __name__ == "__main__":
    main()
