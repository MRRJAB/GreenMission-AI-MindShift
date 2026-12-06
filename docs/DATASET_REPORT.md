# Rapport sur le jeu de données

*Généré par `experiments/make_dataset_report.py` à partir de
`master_environmental_dataset.csv` (SHA-256 `096fd68573c5d6725ec8ec45debf02b12e23a0fca4437c936789e5c64a912eb8`). Aucun chiffre n'est saisi à la main.*

## Vue d'ensemble

| Caractéristique | Valeur |
|---|---|
| Lignes brutes × colonnes | 59,926 × 109 |
| Lignes après fusion des clés dupliquées | 59,407 |
| Clés (date, modèle, longueur) dupliquées fusionnées | 519 |
| Lignes strictement identiques | 0 |
| Période | 2025-09-10 → 2026-11-18 (402 snapshots) |
| Modèles / identifiants d'API / fournisseurs | 82 / 62 / 8 |
| Longueurs de sortie publiées | 300, 1000, 1500, 2000 |
| Colonnes entièrement vides | Chatbot Arena |

`Query Length` = nombre de tokens **générés en sortie**. `--` = valeur manquante
(convertie en `NaN`, jamais en zéro).

## Disponibilité des longueurs

| Query Length | Première date | Dernière date | Snapshots | Lignes |
|---|---|---|---|---|
| 300 | 2025-09-10 | 2026-11-18 | 221 | 13757 |
| 1000 | 2025-09-10 | 2026-11-18 | 307 | 18687 |
| 1500 | 2025-09-10 | 2026-11-18 | 402 | 22510 |
| 2000 | 2026-04-13 | 2026-07-07 | 85 | 4453 |

## Snapshot de référence : 2026-11-18

Règle : snapshot le plus récent avec ≥ 30 modèles, ≥ 8 benchmarks disponibles et
≥ 90 % de lignes complètes. 61 modèles, 164 lignes.

Répartition du nombre de longueurs publiées par modèle :
1 longueur(s) : 9 modèles, 2 longueur(s) : 1 modèles, 3 longueur(s) : 51 modèles.
Un modèle n'est jamais utilisé hors de son intervalle de longueurs publié.

### Valeurs manquantes — impacts et performance

| Colonne | Manquant (fichier) | Manquant (snapshot) |
|---|---|---|
| Mean Combined Energy (Wh) | 0.01% | 0.00% |
| Mean Combined Carbon (gCO2e) | 0.01% | 0.00% |
| Mean Combined Water (Site & Source, mL) | 0.01% | 0.00% |
| First AnswerToken (s) | 0.00% | 0.00% |
| MedianTokens/s | 0.00% | 0.00% |

### Statistiques descriptives (1000 tokens)

| Indicateur (1000 tokens) | n | min | médiane | max |
|---|---|---|---|---|
| Mean Combined Energy (Wh) | 55.0 | 0.1107025024318433 | 2.928200715546985 | 27.90148379 |
| Mean Combined Carbon (gCO2e) | 55.0 | 0.033210751 | 0.999149264 | 9.486504489251988 |
| Mean Combined Water (Site & Source, mL) | 55.0 | 0.5842761549402764 | 13.570378129532054 | 128.8450662248195 |
| First AnswerToken (s) | 55.0 | 0.45 | 1.02 | 97.32 |
| MedianTokens/s | 55.0 | 25.0 | 104.0 | 362.0 |

### Valeurs manquantes — benchmarks

| Benchmark | Manquant (fichier complet) | Manquant (2026-11-18) |
|---|---|---|
| Artificial Analysis Intelligence Index | 26.8% | 19.5% |
| ArtificialAnalysisOmniscience Index | 42.8% | 19.5% |
| AA-LCR (Long Context Reasoning) | 18.8% | 12.8% |
| AA-OmniscienceAccuracy | 48.2% | 19.5% |
| AA-OmniscienceNon-HallucinationRate | 59.7% | 19.5% |
| AIME 2024 (Competition Math) | 89.7% | 100.0% |
| AIME 2025 (Competition Math) | 30.3% | 18.3% |
| APEX-Agents-AA | 99.8% | 99.4% |
| Chatbot Arena | 100.0% | 100.0% |
| CritPt (Physics Reasoning) | 42.1% | 18.3% |
| GDPval-AA | 56.0% | 24.4% |
| GPQA Diamond (Scientific Reasoning) | 15.9% | 3.0% |
| HumanEval (Coding) | 90.5% | 100.0% |
| Humanity's Last Exam (Reasoning & Knowledge) | 16.5% | 3.7% |
| IFBench (Instruction Following) | 26.2% | 11.0% |
| LiveCodeBench (Coding) | 16.5% | 3.7% |
| MMLU-Pro (Reasoning & Knowledge) | 79.5% | 100.0% |
| MMMU-Pro (Visual Reasoning) | 59.4% | 46.3% |
| Math 500 (Competition Math) | 89.5% | 100.0% |
| SciCode (Coding) | 16.4% | 3.7% |
| Terminal-Bench Hard (Agentic Coding & Terminal Use) | 21.1% | 14.6% |
| 𝜏²-Bench Telecom (Agentic Tool Use) | 17.0% | 11.0% |

### Couverture des benchmarks au snapshot

| benchmark | models_with_value | models_total | coverage | scale |
|---|---|---|---|---|
| Artificial Analysis Intelligence Index | 49 | 61 | 80 % | index 0-100 |
| ArtificialAnalysisOmniscience Index | 49 | 61 | 80 % | index (peut être négatif) |
| AA-LCR (Long Context Reasoning) | 53 | 61 | 87 % | pourcentage 0-100 |
| AA-OmniscienceAccuracy | 49 | 61 | 80 % | pourcentage 0-100 |
| AA-OmniscienceNon-HallucinationRate | 49 | 61 | 80 % | pourcentage 0-100 |
| AIME 2024 (Competition Math) | 0 | 61 | 0 % | pourcentage 0-100 |
| AIME 2025 (Competition Math) | 48 | 61 | 79 % | pourcentage 0-100 |
| APEX-Agents-AA | 1 | 61 | 2 % | pourcentage 0-100 |
| Chatbot Arena | 0 | 61 | 0 % | pourcentage 0-100 |
| CritPt (Physics Reasoning) | 50 | 61 | 82 % | pourcentage 0-100 |
| GDPval-AA | 45 | 61 | 74 % | pourcentage 0-100 |
| GPQA Diamond (Scientific Reasoning) | 59 | 61 | 97 % | pourcentage 0-100 |
| HumanEval (Coding) | 0 | 61 | 0 % | pourcentage 0-100 |
| Humanity's Last Exam (Reasoning & Knowledge) | 58 | 61 | 95 % | pourcentage 0-100 |
| IFBench (Instruction Following) | 54 | 61 | 89 % | pourcentage 0-100 |
| LiveCodeBench (Coding) | 58 | 61 | 95 % | pourcentage 0-100 |
| MMLU-Pro (Reasoning & Knowledge) | 0 | 61 | 0 % | pourcentage 0-100 |
| MMMU-Pro (Visual Reasoning) | 31 | 61 | 51 % | pourcentage 0-100 |
| Math 500 (Competition Math) | 0 | 61 | 0 % | pourcentage 0-100 |
| SciCode (Coding) | 58 | 61 | 95 % | pourcentage 0-100 |
| Terminal-Bench Hard (Agentic Coding & Terminal Use) | 52 | 61 | 85 % | pourcentage 0-100 |
| 𝜏²-Bench Telecom (Agentic Tool Use) | 54 | 61 | 89 % | pourcentage 0-100 |

## Correspondance familles de tâches → benchmarks

| task_type | label | benchmarks | proxy |
|---|---|---|---|
| coding | Programmation | LiveCodeBench (Coding) (50%), SciCode (Coding) (30%), HumanEval (Coding) (20%) | non |
| math | Mathématiques | AIME 2025 (Competition Math) (50%), Math 500 (Competition Math) (30%), AIME 2024 (Competition Math) (20%) | non |
| reasoning | Raisonnement complexe | GPQA Diamond (Scientific Reasoning) (45%), Humanity's Last Exam (Reasoning & Knowledge) (35%), MMLU-Pro (Reasoning & Knowledge) (20%) | non |
| instruction_following | Respect des instructions | IFBench (Instruction Following) (100%) | non |
| long_context | Contexte long / synthèse de documents | AA-LCR (Long Context Reasoning) (100%) | non |
| summarization | Résumé de documents | AA-LCR (Long Context Reasoning) (60%), IFBench (Instruction Following) (40%) | non |
| extraction | Extraction d'informations | IFBench (Instruction Following) (40%), AA-OmniscienceNon-HallucinationRate (35%), AA-OmniscienceAccuracy (25%) | non |
| factual_qa | Questions factuelles | AA-OmniscienceAccuracy (60%), AA-OmniscienceNon-HallucinationRate (40%) | non |
| agentic_tool_use | Agents / usage d'outils | Terminal-Bench Hard (Agentic Coding & Terminal Use) (40%), 𝜏²-Bench Telecom (Agentic Tool Use) (40%), APEX-Agents-AA (20%) | non |
| professional_task | Tâche professionnelle (GDPval) | GDPval-AA (100%) | non |
| visual_reasoning | Raisonnement visuel | MMMU-Pro (Visual Reasoning) (100%) | non |
| physics | Physique avancée | CritPt (Physics Reasoning) (100%) | non |
| translation | Traduction (proxy) | IFBench (Instruction Following) (50%), MMLU-Pro (Reasoning & Knowledge) (50%) | oui |
| writing | Rédaction / administratif (proxy) | IFBench (Instruction Following) (100%) | oui |
| general | Tâche générale | — (indice général uniquement) | oui |
