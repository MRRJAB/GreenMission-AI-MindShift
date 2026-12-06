# Script de démonstration (≈ 5 minutes)

Pré-requis : `streamlit run app.py` lancé, navigateur sur `http://localhost:8501`,
scénario NovaDocs chargé (par défaut). Les chiffres ci-dessous sont ceux du
snapshot 2026-11-18 ; ils sont recalculés en direct par l'application.

| Temps | Page | Action | Ce qu'on dit |
|---|---|---|---|
| 0:00 | **Dashboard** | Montrer le bandeau « scénario synthétique » et les KPI. | « Une plateforme multi-agents traite un dossier client : 10 tâches, des priorités, des délais, un budget de 30 Wh. Les tâches sont fictives, **toutes les caractéristiques des LLM viennent du dataset officiel**. » |
| 0:30 | Dashboard | Pointer −93 % d'énergie et le badge « Always Powerful viole le budget ». | « Confier tout au modèle le plus puissant (GPT-5 high) coûte 203 Wh et viole le budget. Le plan optimal : 14 Wh, mêmes 10 tâches, toutes contraintes respectées. » |
| 1:00 | **Exploration du dataset** → *Impacts* | Montrer l'énergie selon la longueur, puis *Validation du modèle*. | « Les longueurs publiées sont utilisées telles quelles. Entre elles, notre estimateur physique calibré fait ≈ 21 % d'erreur absolue moyenne sur une catégorie masquée, contre ≈ 30 % pour l'interpolation linéaire. Hors intervalle : on refuse plutôt que d'extrapoler. » |
| 1:45 | **Workflow Builder** | Montrer le tableau, les dépendances, le diagnostic de faisabilité. | « Chaque tâche a un type, un nombre de tokens de sortie, un seuil de capacité. Le diagnostic dit combien de modèles sont compatibles et pourquoi les autres ne le sont pas. » |
| 2:15 | **Moteur d'optimisation** | *Optimiser* (objectif énergie). Ouvrir « Pourquoi ce modèle ? ». | « MILP exact + ordonnancement exact. Statut OPTIMAL, audit indépendant de 9 familles de contraintes. Chaque choix est expliqué : capacité, rang énergétique, durée. » |
| 2:45 | Moteur d'optimisation | *Calculer le front*. | « Le front de Pareto : de 14 Wh à 29 Wh, on achète de la capacité. La non-domination est vérifiée. » |
| 3:15 | **Simulation dynamique** | Jouer les 4 événements du scénario. | « 30 s passent ; une réclamation urgente arrive ; la direction coupe le budget à 15 Wh ; le modèle le plus utilisé tombe. Les tâches terminées et en cours ne bougent jamais. Les tâches basses priorités passent en file d'attente — énergie **décalée, pas économisée**. » |
| 4:15 | **Durabilité & Benchmark** | Montrer le tableau des 5 approches et l'onglet *Expériences officielles*. | « Mêmes tâches, mêmes données, mêmes contraintes. Honnêtement : sans contrainte globale, le glouton égale l'optimum. Avec un budget de 12 Wh, il le viole ; le MILP reporte les deux tâches les moins prioritaires. 48 cas sur 48 identiques à la recherche exhaustive. » |
| 4:45 | — | Conclusion. | « GreenMission AI : décider quel LLM, pour quelle tâche, sous quelles contraintes — exact, expliqué, vérifiable. » |

## Plan B (si l'application ne démarre pas)

* `python experiments/run_experiments.py --quick` affiche les résultats en console
  (≈ 40 s) et écrit les CSV dans `results/`.
* Les captures d'écran et la vidéo sont dans `assets/`.
