# GreenMission AI — Intelligent LLM Resource Optimizer

> MindShift 3.0 Hackathon (GDSC) · Prototype MVP
> Affecter chaque tâche d'un workflow multi-agents au **LLM le plus sobre** qui respecte
> la qualité attendue, les délais, les dépendances et les budgets énergie / carbone / eau.

![Dashboard](assets/screenshots/01_dashboard.jpg)

---

## 1. Le problème

Les plateformes multi-agents envoient par défaut toutes leurs requêtes au modèle le plus
puissant. Or, à 1 000 tokens de sortie, le dataset officiel montre un écart de **0,11 Wh
(Llama 3.1 8B) à 27,9 Wh (o3-pro), soit ×252**, pour des tâches dont beaucoup n'exigent pas
ce niveau de capacité. GreenMission AI décide, tâche par tâche, quel LLM utiliser, quand
l'exécuter et ce qu'il faut reporter, puis **explique et audite** chaque décision.

**Utilisateurs visés** : équipes MLOps / plateformes d'agents, responsables RSE qui pilotent
un budget environnemental, architectes qui doivent arbitrer qualité ↔ impact.

## 2. Ce que fait le prototype

| Fonction | Détail |
|---|---|
| Affectation optimale | MILP exact (SciPy 1.17 / HiGHS) : minimise énergie, carbone, eau, temps ou maximise la capacité ; somme pondérée normalisée ou lexicographique |
| Contraintes | seuil de capacité par tâche, priorité (critical/high/normal/low), délais, dépendances (DAG), concurrence, budgets énergie / carbone / eau, modèles indisponibles |
| Ordonnancement | exact (coupes de Benders « no-good ») ou règle de liste rapide ; temps = TTFT + (x − 1) / débit |
| Report | les tâches non urgentes (normal / low) sont reportées si les ressources manquent ; les tâches obligatoires jamais |
| Robustesse | mode nominal (moyennes publiées) ou robuste µ + kσ (écarts-types publiés, latences P95 / P5) |
| Dynamique | événements (temps qui passe, tâche urgente, budget modifié, modèle indisponible, délai) → ré-optimisation ; tâches terminées et en cours **gelées** |
| Explicabilité | justification par tâche (capacité vs seuil, énergie estimée, rang parmi les compatibles), audit indépendant des contraintes, diagnostic d'infaisabilité |
| Pareto | front énergie / capacité (stratégies nommées + ε-contrainte), non-domination vérifiée |
| Preuves | baselines Always Powerful et Greedy, recherche exhaustive sur petites instances, passage à l'échelle 5 → 100 tâches |

Aucun apprentissage automatique : uniquement des données publiées, de l'interpolation
validée et de l'optimisation mathématique.

## 3. Résultats (expériences officielles, `results/`)

Scénario **NovaDocs** (10 tâches, **synthétique**), snapshot 2026-11-18 (61 modèles) :

| Approche | Énergie (Wh) | Carbone (gCO2e) | Eau (mL) | Temps total (s) | Contraintes |
|---|---:|---:|---:|---:|---|
| Baseline 1 — Always Powerful (GPT-5 high) | 203,27 | 69,11 | 938,7 | 504,5 | **violées** (budget 30 Wh) |
| Baseline 2 — Greedy | 14,05 | 3,83 | 39,5 | 87,9 | respectées |
| Approche 3 — MILP global | **14,05** (OPTIMAL) | 3,83 | 39,5 | 87,9 | respectées |
| Approche 4 — MILP robuste (k = 1) | 14,05 | 3,83 | 39,5 | 157,1 | respectées |
| Approche 5 — Dynamique (4 événements) | 14,76 | 4,49 | 56,0 | 111,7 | respectées, 3 tâches en file |

* À tâches identiques : **−93,1 % d'énergie, −94,5 % de carbone, −95,8 % d'eau** par rapport à Always Powerful.
* Budget serré à **12 Wh** : Greedy viole le budget ; le MILP tient en 11,12 Wh en reportant
  T02 (normal) et T10 (low) ; le mode robuste n'exécute que 5 tâches pour rester sûr.
* Budgets **16 Wh + 40 mL** : Always Powerful viole les deux.
* **Exactitude** : MILP = recherche exhaustive sur **48 / 48** cas (valeur optimale et tâches exécutées).
* **Passage à l'échelle** (5 → 100 tâches, 3 graines) : MILP 15 / 15 instances conformes, Greedy 1 / 15 ;
  MILP + règle de liste < 0,25 s en moyenne à 100 tâches ; ordonnancement exact ≤ 71 s.
* **Pareto** : 14 solutions évaluées, 10 sur le front énergie / capacité, non-domination vérifiée.
* **Validation de l'estimation** (catégorie 1000 tokens masquée, 1 371 points, 24 snapshots) :
  MAPE 29,5 % (interpolation linéaire) et **20,9 %** (modèle physique calibré).

Les avantages du MILP sur Greedy apparaissent quand les contraintes mordent (budget serré,
dépendances, délais) : sur le budget de 30 Wh, Greedy trouve déjà l'optimum — c'est dit
tel quel, sans maquillage.

## 4. Démarrage rapide

Prérequis : Python 3.11 (version testée : 3.11.9).

```bash
# 1. Environnement
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt

# 2. Données : placer le fichier officiel dans data/
#    data/master_environmental_dataset.csv   (ou variable GREENMISSION_DATASET, voir .env.example)

# 3. Interface
streamlit run app.py            # ou run_app.cmd sous Windows
# -> http://localhost:8501

# 4. Tests
pip install -r requirements-dev.txt
python -m pytest

# 5. Expériences officielles (≈ 7 min ; --quick pour une version courte)
python experiments/run_experiments.py
python experiments/make_dataset_report.py
```

**Note Windows** : si `pyarrow` (dépendance de Streamlit) échoue à charger sa DLL, créez
l'environnement virtuel dans un chemin court (ex. `C:\gmvenv`) — la limite de longueur de
chemin de Windows en est la cause. OR-Tools CP-SAT est optionnel (`src/optimization/cpsat.py`) ;
le solveur par défaut est SciPy / HiGHS, sans dépendance supplémentaire.

## 5. Interface (Streamlit + Plotly, 6 pages)

| Page | Contenu |
|---|---|
| Dashboard | plan optimal du workflow courant, KPI vs Always Powerful, planning |
| Exploration du dataset | qualité du chargement, modèles, impacts, benchmarks, validation du modèle |
| Workflow Builder | édition des tâches, import / export CSV-JSON, budgets, diagnostic de faisabilité |
| Moteur d'optimisation | formulation, poids, nominal / robuste, résultats, explications, audit, Pareto |
| Simulation dynamique | événements du scénario ou manuels, gel des tâches, différences de plan, file d'attente |
| Durabilité & Benchmark | comparaison des 5 approches (énergie / carbone / eau), expériences officielles |

**Présentation** : https://drive.google.com/drive/folders/1oa3CCL25nBjWNYy4lDKF5s-4TtItpl_w
(lien également dans [`presentation.txt`](presentation.txt)).

**Vidéo de démonstration** : https://drive.google.com/file/d/14OP1Jk7v4cDuge5fgA1aJd4doksPVGT1/view
(lien également dans [`video.txt`](video.txt)). Script de démonstration orale : [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).

## 6. Architecture

```
app.py                      routeur Streamlit (st.navigation)
views/                      les 6 pages
src/
  config.py                 colonnes, familles de tâches → benchmarks, constantes
  data/                     chargement, validation, fusion des doublons, catalogue par snapshot
  mathematical_models/      capacité (benchmarks), énergie/carbone/eau, temps, incertitude
  optimization/             problème, MILP, baselines, exhaustif, Pareto, explications, audit
  scheduling/               ordonnancement exact et règle de liste
  simulation/               simulateur dynamique (gel, événements, file d'attente)
  evaluation/               comparaisons, études d'exactitude, d'échelle, d'interpolation
  visualization/            graphiques Plotly (palette validée daltonisme)
  ui/                       état de session, composants
experiments/                scripts reproductibles → results/*.csv
scenarios/                  scénario de démonstration NovaDocs (synthétique, étiqueté)
tests/                      pytest (données, modèles, optimiseur, Pareto, dynamique, UI)
docs/                       méthodologie, limites, usage des données, rapport dataset, tests, deck
assets/                     captures d'écran, vidéo
```

## 7. Données et honnêteté méthodologique

* **Seule source** des caractéristiques LLM : `master_environmental_dataset.csv`
  (sha256 `096fd685…2eb8`). Aucune colonne ni valeur inventée ; pas de remplissage par zéro ;
  pas d'extrapolation hors des longueurs publiées (le modèle est alors déclaré incompatible) ;
  un seul snapshot à la fois, choisi explicitement.
* Correspondance tâche → benchmarks documentée ; **traduction** et **rédaction administrative**
  n'ont pas de benchmark dédié : ce sont des **proxys**, signalés partout dans l'interface.
* Un score de benchmark est une **capacité**, pas une probabilité de réussite.
* Les tâches, priorités, délais et budgets de NovaDocs sont **synthétiques** et étiquetés comme tels.

Détails : [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md),
[`docs/DATA_USAGE.md`](docs/DATA_USAGE.md), [`docs/DATASET_REPORT.md`](docs/DATASET_REPORT.md),
[`docs/TEST_REPORT.md`](docs/TEST_REPORT.md).

## 8. Livrables

| Livrable | Emplacement |
|---|---|
| Code + interface | ce dépôt |
| Tests | `tests/`, rapport : `docs/TEST_REPORT.md` |
| Présentation | [Google Drive](https://drive.google.com/drive/folders/1oa3CCL25nBjWNYy4lDKF5s-4TtItpl_w) (`presentation.txt`) · version PPTX : `docs/presentation/GreenMission_AI.pptx` |
| Vidéo de démonstration | [Google Drive](https://drive.google.com/file/d/14OP1Jk7v4cDuge5fgA1aJd4doksPVGT1/view) (`video.txt`) |
| Résultats chiffrés | `results/` |

## 9. Licence

Code sous licence **MIT** (voir [`LICENSE`](LICENSE)). Le dataset officiel n'est **pas**
inclus ni redistribué : le cahier des charges ne précise pas ses droits de redistribution ;
il doit être obtenu auprès des organisateurs du hackathon et placé dans `data/`.
