# Méthodologie — GreenMission AI

Ce document décrit **ce que calcule le moteur, avec quelles données et pourquoi**.
Chaque affirmation chiffrée renvoie à un fichier de `results/` produit par
`experiments/run_experiments.py`, ou à un test de `tests/`.

---

## 1. Problème traité

Une organisation exécute des **workflows multi-agents** : un ensemble de tâches
(extraction, traduction, résumé, raisonnement, code, rédaction…) qui dépendent
les unes des autres, ont des priorités, des délais et une exigence de qualité.
Chaque tâche peut être confiée à l'un des LLM du catalogue.

> **Décision :** pour chaque tâche, *quel LLM* et *quand* — ou *reporter* la tâche —
> de façon à **minimiser l'impact environnemental estimé** (énergie, carbone, eau)
> tout en respectant qualité, délais, dépendances, parallélisme et budgets.

**Référence (baseline) clairement définie :** *Always Powerful* — chaque tâche
est confiée au modèle ayant le meilleur `Artificial Analysis Intelligence Index`
du snapshot (au snapshot de référence : **GPT-5 (high)**), avec repli sur le modèle
compatible le plus puissant si ce dernier ne convient pas.
**Métrique de succès :** réduction d'énergie / carbone / eau **à tâches exécutées
identiques**, avec 100 % des contraintes respectées (audit indépendant).

---

## 2. Données

Source unique : `data/master_environmental_dataset.csv` (59 926 × 109,
402 snapshots du 2025-09-10 au 2026-11-18). Aucune autre donnée externe.

### 2.1 Chargement (`src/data/loader.py`)

| Traitement | Règle |
|---|---|
| Valeurs manquantes | `--` et cellules vides → `NaN`. **Jamais remplacées par 0** ni par une moyenne. |
| Textes numériques | Pourcentages (`"85%"`) et signe moins Unicode (U+2212, indice Omniscience) convertis en nombres. |
| Dates | Format explicite `%Y-%m-%d`. |
| Clés dupliquées | 519 lignes partagent (date, modèle, longueur) — toutes hébergées par DeepSeek. Fusion par **moyenne**, nombre de lignes sources conservé (`n_source_rows`). |
| Fichier absent | `FileNotFoundError` — aucun jeu de données de substitution. |
| Original | Jamais modifié (empreinte SHA-256 vérifiée par un test). |

### 2.2 Snapshot de référence

Les dates ne sont **jamais mélangées** : un catalogue est construit à partir d'un
seul snapshot (`build_catalog` refuse un tableau multi-dates). Le snapshot par
défaut est le **plus récent** couvrant ≥ 30 modèles, ≥ 8 benchmarks et ≥ 90 % de
lignes complètes : **2026-11-18** (61 modèles, longueurs 300 / 1000 / 1500,
0 % de valeurs environnementales ou de performance manquantes).
L'utilisateur peut choisir un autre snapshot dans l'interface.

### 2.3 Identités physiques vérifiées

Vérifiées sur le snapshot (`results/exp01_identites_physiques.csv`, test
`test_physical_identities_hold`) :

| Relation | Écart relatif max |
|---|---|
| Combined = (Min + Max) / 2 | < 1e-7 |
| Std Combined = (Std Min + Std Max) / 2 | < 1e-7 |
| Carbone = Énergie × CIF | < 1e-7 |
| Eau source = Énergie × WUE source | < 1e-7 |
| Eau site = Énergie / PUE × WUE site | < 1e-7 |
| Eau totale = site + source | < 1e-7 |
| Énergie Max ≈ P_eff × PUE × moyenne des 5 scénarios (TTFT + x / débit) | ratio médian ≈ 1,02 |

Conséquence : **carbone et eau se déduisent de l'énergie** par des constantes
d'infrastructure publiées ; le moteur les calcule ainsi pour toute longueur
estimée, ce qui garantit la cohérence des trois indicateurs.

---

## 3. Modèles mathématiques

### 3.1 Impact d'une requête de *x* tokens de sortie (`environment.py`)

`Query Length` = nombre de tokens **générés en sortie** (pas la taille du prompt).

* **x publié** (300, 1000, 1500…) → valeur du dataset, telle quelle.
* **x entre deux longueurs publiées** → deux estimateurs :
  * *interpolation linéaire par morceaux* entre les deux catégories encadrantes ;
  * *modèle physique calibré* (par défaut) :
    $E(x) \propto P_\text{eff}\cdot\text{PUE}\cdot\frac{1}{5}\sum_i (f_i + x/v_i)$
    (forme vérifiée en 2.3), calibré pour passer exactement par les deux valeurs
    publiées encadrantes. Carbone et eau en sont déduits par les identités 2.3 ;
    l'écart-type relatif est interpolé.
* **x hors de l'intervalle publié du modèle** → **pas d'extrapolation** : le
  modèle est déclaré **incompatible** avec la tâche (motif affiché). L'option
  `allow_extrapolation=True` lève la règle et marque les affectations
  « hors intervalle ».

**Validation (catégorie masquée).** Pour chaque modèle disposant de 300 / 1000 /
1500, on masque 1000, on l'estime à partir de 300 et 1500, on compare à la valeur
publiée (`results/exp01_interpolation_resume_multi_snapshots.csv`, 24 snapshots) :

| Estimateur | MAPE | Médiane \|err\| | Biais |
|---|---|---|---|
| Interpolation linéaire | ≈ 29,5 % | ≈ 16,7 % | ≈ +21 % |
| Modèle physique calibré | ≈ 20,9 % | ≈ 11,6 % | ≈ +11 % |

L'erreur provient de ce que TTFT et débit **diffèrent entre les lignes de
longueur** d'un même modèle (CV moyen : TTFT 28 %, débit 16 %) ; aucun lissage
temporel ne la réduit (valeurs constantes sur les 30 derniers snapshots).
Les longueurs publiées restent exactes ; l'estimation n'intervient qu'entre elles.

### 3.2 Temps d'exécution (`timing.py`)

$$T(x) = \text{TTFT} + \frac{x-1}{\text{MedianTokens/s}}$$

`First AnswerToken (s)` inclut déjà la phase de réflexion et le premier token :
seuls les *x − 1* tokens restants sont comptés au débit (pas de double comptage).
Bande de latence : la borne pessimiste associe le **P95 du premier fragment au
P5 du débit** (requête lente = démarrage lent *et* génération lente), la borne
optimiste l'inverse ; la dispersion est appliquée en **ratio** à l'estimation
principale, car les colonnes de percentiles mesurent le *premier fragment*, qui
précède parfois le premier token de réponse (modèles de raisonnement).

### 3.3 Capacité (`capability.py`)

Pour une famille de tâches τ, moyenne pondérée des benchmarks spécialisés
publiés (scores en %) :
$\text{cap}(j,\tau) = \sum_b w_b\,s_{j,b} / \sum_b w_b$, sur les benchmarks
disponibles du modèle *j*.

* Couverture minimale : les benchmarks présents doivent représenter ≥ 50 % du
  poids de la famille ; sinon le modèle n'est **pas éligible** (une moyenne sur
  les seuls benchmarks présents serait biaisée).
* Familles sans benchmark dédié (traduction, rédaction, général) → benchmarks
  apparentés, **marqués « proxy »**.
* Sans benchmark spécialisé → indice général AA, marqué proxy ; sans rien →
  pas de score, modèle non éligible (aucun score inventé).
* **Un score de benchmark n'est pas une probabilité de réussite.**

La table de correspondance complète est affichée dans l'onglet
*Benchmarks & capacité* et produite par `capability.mapping_table()`.

### 3.4 Incertitude (`uncertainty.py`)

* **Nominal** : moyennes publiées, latence médiane.
* **Robuste** : $\mu + k\sigma$ sur les écarts-types publiés (énergie, carbone,
  eau), latence pessimiste. Marge de prudence paramétrable (*k* = 1 par défaut),
  **pas** un intervalle de confiance.

---

## 4. Optimisation

### 4.1 Données du problème (`problem.py`)

Pour chaque couple (tâche *i*, modèle *j*) : impact $e_{ij}^m$ (m ∈ énergie,
carbone, eau), durée $p_{ij}$, capacité $c_{ij}$, et **compatibilité**
$a_{ij}$ (modèle disponible, capacité ≥ seuil, longueur dans l'intervalle
publié, fenêtre de contexte suffisante, durée ≤ délai). Chaque incompatibilité
garde son motif.

Priorités : poids $w_i$ = 27 (critique), 9 (haute), 3 (normale), 1 (basse) —
progression géométrique : reporter une tâche haute coûte plus que reporter trois
tâches normales.

### 4.2 Problème maître — affectation (MILP, `milp.py`)

Variables : $x_{ij}\in\{0,1\}$ pour les couples compatibles, $z_i\in\{0,1\}$
(tâche exécutée), $\mu \ge 0$ (borne inférieure du makespan).

$$
\begin{aligned}
&\textstyle\sum_j x_{ij} = z_i && \text{(au plus un modèle, si exécutée)}\\
&z_i = 1 && \text{si la tâche est obligatoire}\\
&z_i \le z_k && \text{si } i \text{ dépend de } k\\
&\textstyle\sum_{ij} e_{ij}^m x_{ij} \le B^m - \text{déjà consommé} && \text{(budgets)}\\
&W\mu \ge \textstyle\sum_{ij} p_{ij}x_{ij},\quad \mu \ge p_{ij}x_{ij} && \text{(borne de makespan, } W \text{ = parallélisme)}
\end{aligned}
$$

**Étape 0** : maximiser $\sum_i w_i z_i$ (exécuter le plus de travail pondéré
possible) — sans quoi « tout reporter » serait trivialement optimal pour
l'environnement. L'optimum est ensuite imposé comme contrainte.

**Objectif** (sans dimension) :
* *unique* : un critère normalisé par son étendue atteignable
  $(c - c_\min)/(c_\max - c_\min)$ ;
* *somme pondérée* : $\sum_k w_k \tilde c_k$, Σw = 1 — on n'additionne jamais
  des Wh, des g et des mL ;
* *lexicographique* : critère par critère, chaque optimum figé à 1 % près.

Départage de stabilité (1e-7) en simulation dynamique : à coût égal, garder le
modèle déjà choisi.

### 4.3 Sous-problème — ordonnancement exact

Pour l'affectation choisie, un **MILP indexé dans le temps** (pas Δ, durées
arrondies au pas supérieur, ~400 créneaux) place les tâches en respectant
dates de disponibilité, dépendances, délais, parallélisme et intervalles
réservés (tâches déjà en cours), en minimisant le makespan. Le résultat est
ensuite **compacté** en temps continu (décalage à gauche sans changer l'ordre :
aucune tâche ne commence plus tard). Le moteur garde le meilleur entre ce
planning et une règle de liste (priorité / EDD / SPT).

### 4.4 Décomposition de Benders logique

Si aucun planning ne respecte les délais pour l'affectation, une **coupe
no-good** l'exclut et le maître est relancé (8 itérations max). Une coupe est
« prouvée » seulement si l'infaisabilité du planning est démontrée par le
solveur ; sinon elle est comptée comme non prouvée et le statut passe de
OPTIMAL à **FEASIBLE** (plan valide, optimalité non garantie).

### 4.5 Solveur

**SciPy `milp` / HiGHS** (SciPy 1.17.1). OR-Tools CP-SAT est implémenté
(`cpsat.py`) mais sa DLL est bloquée sur la machine de développement
(`WinError 4551`, stratégie de contrôle d'application) ; le module le détecte et
l'interface l'indique. HiGHS renvoie parfois le statut 4 (« solve error ») selon
l'ordre des colonnes : `robust_milp` relance sans presolve puis avec colonnes
inversées ; **seul le statut 2 est interprété comme une preuve d'infaisabilité**.

### 4.6 Vérifications d'exactitude

* **Recherche exhaustive** (`exhaustive.py`) sur petites instances : 48 cas sur
  48 identiques au MILP (valeur optimale et travail pondéré exécuté) —
  `results/exp03_exactitude_milp_vs_exhaustif.csv`, tests paramétrés.
* **Audit indépendant** (`Solution.audit`) de chaque plan, quelle que soit la
  méthode : affectation unique, seuil de capacité, tâches obligatoires, budgets,
  délais, dates d'arrivée, dépendances, parallélisme (réservations incluses),
  compatibilité.

### 4.7 Front de Pareto

Quatre stratégies nommées (écologique, qualité, performance, équilibrée) +
balayage ε-contrainte (énergie minimisée sous capacité pondérée ≥ ε). Le front
est filtré sur trois critères (énergie ↓, capacité ↑, makespan ↓) et la
non-domination est **vérifiée par paires** (`verify_non_domination`).

---

## 5. Simulation dynamique (`simulation/dynamic.py`)

État de chaque tâche : *terminée*, *en cours*, *planifiée*, *en file d'attente*.
À chaque événement (avancée du temps, nouvelle tâche urgente, changement de
budget, modèle indisponible, délai ou qualité modifiés, hausse de charge) :

1. les tâches **terminées et en cours sont figées** (jamais interrompues ni
   modifiées) ; leur consommation est déduite des budgets ;
2. leurs créneaux deviennent des intervalles réservés ;
3. les tâches libres sont ré-optimisées (même moteur exact) ;
4. si le nouveau problème est infaisable, **le plan précédent est conservé** et
   l'événement est signalé, avec la cause ;
5. l'énergie des tâches reportées est affichée comme **décalée, pas économisée**.

---

## 6. Évaluation (`evaluation/benchmark.py`)

Toutes les approches tournent sur **les mêmes tâches, le même snapshot, le même
estimateur et les mêmes contraintes** ; chaque plan est audité. Une réduction
n'est calculée que si les deux plans exécutent **exactement les mêmes tâches**.

| Approche | Définition |
|---|---|
| Baseline 1 — Always Powerful | Modèle de plus haut indice AA pour tout ; repli sur le plus puissant compatible. |
| Baseline 2 — Greedy | Pour chaque tâche, le modèle compatible le moins énergivore, sans vision globale. |
| Approche 3 — Optimisation globale | MILP + ordonnancement exact, valeurs nominales. |
| Approche 4 — Optimisation robuste | Même moteur avec µ + kσ ; plan chiffré ensuite en nominal et en prudent. |
| Approche 5 — Optimisation dynamique | Simulateur rejouant les événements du scénario. |

Expériences : comparaison sur le scénario NovaDocs (budget 30 Wh, budget serré
12 Wh, budgets multiples 16 Wh + 40 mL), exactitude, passage à l'échelle
(5 / 10 / 25 / 50 / 100 tâches × 3 graines), front de Pareto, validation de
l'estimateur.
