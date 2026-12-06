# Déclaration d'usage des données

| Donnée | Origine | Usage |
|---|---|---|
| `master_environmental_dataset.csv` | Fourni par les organisateurs de MindShift 3.0 (GDSC ENET'Com) | Seule source des caractéristiques des LLM : impacts, latences, débits, infrastructure, benchmarks. |
| Scénario NovaDocs (`scenarios/novadocs_multiagent.json`) | Rédigé pour la démonstration | Tâches, priorités, délais et budgets **fictifs**. |
| Workflows de passage à l'échelle | Générés (`synthetic_workflow`, graines fixées) | Tâches **synthétiques**, chiffrées avec le dataset officiel. |

**Aucune donnée externe** n'est utilisée : ni API, ni autre jeu de données, ni
modèle pré-entraîné. Aucun modèle d'apprentissage automatique n'intervient dans
les décisions.

Le dataset officiel n'est pas redistribué avec le code : le cahier des charges
ne précise pas de licence de redistribution. Placez le fichier dans
`data/master_environmental_dataset.csv` (empreinte SHA-256 attendue :
`096fd68573c5d6725ec8ec45debf02b12e23a0fca4437c936789e5c64a912eb8`, vérifiée par `tests/test_data.py`).
