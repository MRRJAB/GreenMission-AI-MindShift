"""Run every official experiment and write the results to ``results/``.

    python experiments/run_experiments.py            # full run
    python experiments/run_experiments.py --quick    # reduced sizes (smoke test)

All LLM figures come from the official dataset (reference snapshot chosen by
``choose_reference_snapshot``).  Workflows are the synthetic NovaDocs scenario
and seeded synthetic workflows - they are labelled as such in every output.
Nothing in ``results/`` is typed by hand: every file is produced by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import scipy  # noqa: E402

from src import config as C  # noqa: E402
from src.data.catalog import build_catalog  # noqa: E402
from src.data.loader import choose_reference_snapshot, get_snapshot, load_raw  # noqa: E402
from src.evaluation import benchmark as B  # noqa: E402
from src.optimization import pareto  # noqa: E402
from src.optimization.problem import Budgets, build_problem  # noqa: E402
from src.simulation.scenarios import load_scenario  # noqa: E402


def _save(df: pd.DataFrame, name: str) -> None:
    path = C.RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  -> {path.relative_to(ROOT)} ({len(df)} lignes)")


def main(quick: bool = False) -> dict:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    C.RESULTS_DIR.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    meta: dict = {"quick": quick, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "python": sys.version.split()[0], "scipy": scipy.__version__,
                  "pandas": pd.__version__, "platform": platform.platform()}

    print("[1/6] Chargement du dataset officiel")
    df, report = load_raw(C.DATASET_PATH)
    meta["dataset_sha256"] = hashlib.sha256(Path(C.DATASET_PATH).read_bytes()).hexdigest()
    date, coverage = choose_reference_snapshot(df)
    snap = get_snapshot(df, date)
    catalog, quality = build_catalog(snap)
    meta["snapshot"] = str(pd.Timestamp(date).date())
    meta["n_models"] = len(catalog)
    meta["load_report"] = {k: (v if isinstance(v, (int, float, str, list, dict)) else str(v))
                           for k, v in vars(report).items()} if hasattr(report, "__dict__") else str(report)
    if isinstance(meta["load_report"], dict) and "path" in meta["load_report"]:
        # Ne jamais publier un chemin local absolu (nom d'utilisateur, arborescence).
        meta["load_report"]["path"] = pathlib.Path(meta["load_report"]["path"]).name

    print("[2/6] Validation du modèle environnemental")
    ident = B.physical_identity_study(snap)
    _save(ident, "exp01_identites_physiques")
    raw, summ = B.interpolation_study(catalog)
    _save(raw, "exp01_interpolation_points_snapshot")
    _save(summ, "exp01_interpolation_resume_snapshot")
    # multi-snapshot validation (more points, same estimator, snapshots never mixed)
    dates = sorted(df[C.COL_DATE].unique())
    step = max(len(dates) // (6 if quick else 30), 1)
    multi = []
    for d in dates[::step]:
        try:
            cat_d, _ = build_catalog(get_snapshot(df, d))
        except Exception as exc:  # pragma: no cover - reported, not hidden
            print(f"  snapshot {d} ignoré : {exc}")
            continue
        r, _ = B.interpolation_study(cat_d)
        if not r.empty:
            r.insert(0, "Snapshot", str(pd.Timestamp(d).date()))
            multi.append(r)
    multi_df = pd.concat(multi, ignore_index=True) if multi else pd.DataFrame()
    _save(multi_df, "exp01_interpolation_points_multi_snapshots")
    if not multi_df.empty:
        rows = []
        for method, lab in (("linear", "Interpolation linéaire par morceaux"),
                            ("physical", "Modèle physique calibré")):
            for m in C.ENV_METRICS:
                e = multi_df[f"{method}_{m}_rel_err_pct"].dropna()
                rows.append({"Estimateur": lab, "Grandeur": C.ENV_LABELS[m], "n": len(e),
                             "Snapshots": multi_df["Snapshot"].nunique(),
                             "MAPE (%)": round(e.abs().mean(), 2),
                             "Médiane |erreur| (%)": round(e.abs().median(), 2),
                             "Biais moyen (%)": round(e.mean(), 2),
                             "P90 |erreur| (%)": round(e.abs().quantile(0.9), 2)})
        _save(pd.DataFrame(rows), "exp01_interpolation_resume_multi_snapshots")

    print("[3/6] Comparaison des cinq approches (scénario NovaDocs, synthétique)")
    sc = load_scenario("novadocs_multiagent.json")
    variants = [
        ("budget_30Wh", sc["budgets"]),
        ("budget_serre_12Wh", Budgets(energy_wh=12.0)),
        ("budgets_multiples", Budgets(energy_wh=16.0, water_ml=40.0)),
    ]
    comparisons = {}
    for name, budgets in variants:
        res = B.compare_approaches(sc["tasks"], catalog, budgets, sc["concurrency"],
                                   robust_k=sc["robust_k"],
                                   dynamic_events=sc["dynamic_events"] if name == "budget_30Wh" else None)
        res["table"].insert(0, "Variante", name)
        _save(res["table"], f"exp02_comparaison_{name}")
        if not res["robust_table"].empty:
            _save(res["robust_table"], f"exp02_nominal_vs_robuste_{name}")
        if not res["dynamic_table"].empty:
            _save(res["dynamic_table"], f"exp02_dynamique_{name}")
        a3 = res["solutions"]["A3"]
        if a3.feasible:
            _save(a3.to_frame(), f"exp02_plan_global_{name}")
        comparisons[name] = res["table"].to_dict(orient="records")

    print("[4/6] Exactitude : MILP vs recherche exhaustive (instances synthétiques)")
    ex = B.exactness_study(catalog, n_instances=4 if quick else 12, n_tasks=5, n_models=7)
    _save(ex, "exp03_exactitude_milp_vs_exhaustif")
    meta["exactness"] = {"n_cases": len(ex), "n_identical": int((ex["Identiques"] == "oui").sum())}

    print("[5/6] Front de Pareto (scénario NovaDocs)")
    prob = build_problem(sc["tasks"], catalog, budgets=sc["budgets"], concurrency=sc["concurrency"])
    front = pareto.build_front(prob, n_points=6 if quick else 10)
    _save(pd.DataFrame(pareto.front_to_records(front["all"])), "exp05_pareto_tous_points")
    _save(pd.DataFrame(pareto.front_to_records(front["front"])), "exp05_pareto_front")
    meta["pareto"] = {"n_points": len(front["all"]), "n_front": len(front["front"]),
                      "non_domination_verified": front["non_domination_verified"],
                      "issues": front["non_domination_issues"]}

    print("[6/6] Passage à l'échelle 5 / 10 / 25 / 50 / 100 tâches (synthétiques)")
    sizes = (5, 10, 25) if quick else (5, 10, 25, 50, 100)
    seeds = (1,) if quick else (1, 2, 3)
    sc_df = B.scalability_study(catalog, sizes=sizes, seeds=seeds,
                                time_limit_s=30 if quick else 60)
    _save(sc_df, "exp04_passage_echelle")
    agg = (sc_df.groupby(["Tâches", "Méthode"])
           .agg(temps_moyen_s=("Temps de calcul (s)", "mean"),
                temps_max_s=("Temps de calcul (s)", "max"),
                energie_moyenne_wh=("Énergie (Wh)", "mean"),
                taches_reportees_moy=("Tâches reportées", "mean"),
                makespan_moyen_s=("Makespan (s)", "mean"),
                contraintes_ok=("Contraintes respectées", lambda s: f"{(s == 'oui').sum()}/{len(s)}"),
                statuts=("Statut", lambda s: ", ".join(sorted(set(s)))))
           .reset_index())
    _save(agg, "exp04_passage_echelle_agrege")

    meta["duration_s"] = round(time.perf_counter() - t_start, 1)
    meta["comparisons"] = comparisons
    (C.RESULTS_DIR / "run_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Terminé en {meta['duration_s']} s")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
