# Rapport de tests — GreenMission AI

Exécution réelle le **2026-12-06**, sur le dataset officiel `master_environmental_dataset.csv`
(sha256 `096fd68573c5d6725ec8ec45debf02b12e23a0fca4437c936789e5c64a912eb8`).
Commande : `python -m pytest -q -ra` (configuration : `pytest.ini`).

## Résultat

| Environnement | Python | Résultat | Durée |
|---|---|---|---|
| venv à chemin court (pyarrow chargeable) | 3.11.9 | **86 passed, 0 failed, 0 skipped** | 129,5 s |
| `.venv` du projet (chemin long : DLL pyarrow non chargeable) | 3.11.9 | **79 passed, 7 skipped, 0 failed** | 101,7 s |

Les 7 tests ignorés dans le second environnement sont les tests d'interface Streamlit
(`tests/test_evaluation_ui.py`) : ils sont **ignorés explicitement** avec le motif
« pyarrow non chargeable dans cet environnement » (limite de longueur de chemin Windows), et
**passent tous** dans le premier environnement. Aucun test n'est ignoré quand pyarrow se charge.

Versions : numpy 2.4.6 · pandas 3.1.2 · scipy 1.17.1 · streamlit 1.68.0 · plotly 7.2.0 · pytest 9.2.0.

## Couverture fonctionnelle (86 tests)

| Fichier | Tests | Ce qui est vérifié |
|---|---:|---|
| `test_data.py` | 10 | forme officielle (59 926 × 109), longueurs publiées, doublons fusionnés (pas supprimés), valeurs manquantes = NaN jamais 0, parsing des colonnes texte (moins Unicode), refus de mélanger les snapshots, dataset original non modifié, erreur si fichier absent |
| `test_models.py` | 16 | valeur publiée exacte aux longueurs publiées, interpolation entre voisins, identités physiques (carbone = énergie × CIF, eau = énergie × WUE…), hors intervalle signalé, validation par masquage, formule de temps TTFT + (x − 1)/débit sans double comptage, bande de latence, familles proxy signalées, scores jamais inventés, couverture insuffisante ⇒ non éligible, politique robuste µ + kσ |
| `test_optimizer.py` | 34 | MILP = recherche exhaustive, contre-vérification d'affectation, scénario OPTIMAL et audité, dépendances / délais / concurrence, énergie minimale ≤ baselines, Always Powerful viole le budget (et l'audit le dit), report des tâches de faible priorité d'abord, infaisabilité expliquée, modèle indisponible jamais utilisé, longueur hors intervalle ⇒ incompatible, coûts robustes ≥ nominaux, objectifs pondéré et lexicographique, backends, validation des tâches, cycles et doublons, aller-retour JSON / CSV |
| `test_scheduling_pareto.py` | 6 | ordonnancement par liste réalisable, ordonnancement exact jamais pire, intervalles réservés respectés, front de Pareto non dominé, définition de la dominance |
| `test_dynamic.py` | 7 | plan initial optimal, tâches gelées jamais modifiées, tâche urgente exécutée, coupe de budget ⇒ report et énergie « décalée », modèle indisponible, événement infaisable ⇒ plan précédent conservé, rejeu du scénario |
| `test_evaluation_ui.py` | 13 | scénarios étiquetés synthétiques, comparaison des 5 approches, réductions « non comparables » si tâches différentes, identités physiques, workflows synthétiques reproductibles, construction des graphiques, **exécution de chaque page Streamlit** (AppTest) et clic sur « Optimiser » |

## Vérification visuelle (navigateur)

L'application a été lancée localement (`streamlit run app.py`) et parcourue page par page
dans un navigateur (viewport 1280 × 800) : optimisation, explications, front de Pareto,
4 événements dynamiques, comparaison des approches, expériences officielles. Défauts trouvés
et corrigés pendant cette vérification : légendes qui chevauchaient le titre d'axe,
valeurs de KPI tronquées, texte de la jauge de budget coupé en colonne étroite.
Les captures finales sont dans `assets/screenshots/`.

## Sortie brute (extrait final)

### venv à chemin court
```
........................................................................ [ 83%]
..............                                                           [100%]
86 passed in 129.49s (0:02:09)
EXIT 0
```

### `.venv` du projet
```
.......................sssssss.......................................... [ 83%]
..............                                                           [100%]
=========================== short test summary info ===========================
SKIPPED [6] tests\test_evaluation_ui.py:85: pyarrow non chargeable dans cet environnement : DLL load failed while importing lib: Nom de fichier ou extension trop long.
SKIPPED [1] tests\test_evaluation_ui.py:92: pyarrow non chargeable dans cet environnement : DLL load failed while importing lib: Nom de fichier ou extension trop long.
79 passed, 7 skipped in 101.69s (0:01:41)
EXIT 0
```
