# Limites — GreenMission AI

Ce que le prototype **ne prouve pas**, et ce qu'il faut garder en tête avant
d'utiliser ses chiffres.

## Données

1. **Impacts estimés, pas mesurés.** Les énergies, carbone et eau du dataset sont
   eux-mêmes des estimations (puissance × temps × facteurs d'infrastructure).
   GreenMission AI les réutilise ; il ne mesure rien sur le trafic réel de
   l'utilisateur.
2. **Trois longueurs publiées au snapshot de référence** (300 / 1000 / 1500
   tokens de sortie). Entre deux longueurs, l'estimateur physique calibré a une
   erreur absolue moyenne d'environ 21 % (médiane ≈ 12 %) sur la catégorie
   masquée ; l'interpolation linéaire ≈ 30 %. Au-delà de l'intervalle publié
   d'un modèle, le moteur **refuse** le modèle plutôt que d'extrapoler.
3. **TTFT et débit varient entre les lignes de longueur** d'un même modèle
   (CV moyen 28 % et 16 %). Certains modèles de raisonnement publient un temps
   total plus court à 1500 tokens qu'à 300 : le moteur utilise les valeurs
   publiées telles quelles, sans les « corriger ».
4. **Benchmarks lacunaires** au snapshot de référence : MMLU-Pro, HumanEval,
   AIME 2024 et Math 500 vides à 100 %, Chatbot Arena vide sur tout le fichier,
   indice AA absent pour 19 % des modèles. Certaines familles de tâches n'ont
   donc qu'une couverture partielle.
5. **Familles « proxy »** : traduction, rédaction et général n'ont aucun
   benchmark dédié ; leur score repose sur des benchmarks apparentés.
6. **Un score de benchmark n'est pas une probabilité de réussite** d'une requête
   donnée. La « capacité » est un indicateur relatif entre modèles.
7. **Nombre de tokens de sortie** : il est saisi par l'utilisateur (estimation).
   Une erreur sur cette valeur se répercute sur les impacts et les durées.
8. **Doublons DeepSeek** : 519 lignes de clés dupliquées fusionnées par moyenne ;
   ce choix est documenté mais reste un arbitrage.

## Modèle de décision

9. **Mode robuste µ + kσ** : marge prudente fondée sur les écarts-types publiés,
   pas un intervalle de confiance statistique (la distribution n'est pas
   connue). La borne de latence pessimiste combine P95 du premier fragment et
   P5 du débit : c'est une borne conservatrice, pas le P95 exact du temps total.
10. **Parallélisme abstrait** : *W* exécutions simultanées, sans modéliser les
    quotas, files d'attente ou limites de débit réelles des fournisseurs.
11. **Pas de coût financier** : le dataset ne publie pas de prix ; le moteur ne
    peut donc pas arbitrer euros contre impact.
12. **Ordonnancement exact sur grille** : optimal parmi les plannings alignés sur
    le pas Δ (~400 créneaux), puis compacté. Au-delà de ~50 tâches, le MILP
    d'ordonnancement atteint sa limite de temps (≈ 60 s) ; l'affectation reste
    optimale, le planning est le meilleur trouvé (comparé à la règle de liste).
13. **Statut FEASIBLE** : si une coupe d'ordonnancement ne peut être prouvée, le
    statut est rétrogradé — le plan est valide mais son optimalité globale n'est
    pas garantie.
14. **Greedy = optimum quand aucune contrainte globale ne lie.** Sur le scénario
    NovaDocs avec un budget de 30 Wh, le glouton trouve la même énergie que le
    MILP. L'apport du MILP apparaît quand budgets, délais, parallélisme ou
    dépendances deviennent contraignants (budget 12 Wh : le glouton viole le
    budget, le MILP reporte les tâches les moins prioritaires) et pour les
    objectifs multi-critères.
15. **Reporter ≠ économiser.** L'énergie des tâches mises en file d'attente est
    décalée dans le temps ; l'interface l'affiche comme telle.

## Démonstration et environnement

16. **Scénario NovaDocs fictif** : tâches, priorités, délais et budgets sont
    synthétiques (signalé partout). Les workflows de passage à l'échelle sont
    générés aléatoirement (graines fixées).
17. **OR-Tools CP-SAT** non exécuté sur la machine de développement (DLL bloquée
    par une stratégie de contrôle d'application Windows) ; le moteur exact
    utilise SciPy / HiGHS.
18. **Chemins longs sous Windows** : `pyarrow` (utilisé par `st.dataframe`) peut
    échouer à charger sa DLL si l'environnement virtuel est dans un dossier au
    chemin très long. Créer le venv dans un chemin court (ex. `C:\gm\.venv`)
    résout le problème. Les tests d'interface se signalent alors « skipped »
    plutôt que de masquer l'erreur.
19. **Droits sur le dataset** : le cahier des charges fournit le fichier aux
    participants sans préciser de licence de redistribution. Il n'est donc **pas
    inclus** dans le dépôt ni dans l'archive ; il faut le placer dans `data/`.
