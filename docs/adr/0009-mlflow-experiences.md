# ADR 0009 · Tracer le modèle et les évaluations avec MLflow

- **Statut** : acceptée
- **Date de la décision** : 06/12/2026, étendu le 25/12/2026
- **Responsable** : Ayoub BELOUANAS, Mohamed NEJJARI

## Contexte

Un score n'a de valeur que relié au modèle, aux paramètres, aux données et au code qui l'ont produit.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **MLflow** | Paramètres, métriques, artefacts et modèles ; fonctionne en local avec SQLite. |
| Weights & Biases | Service en ligne : les données quitteraient le poste. |
| TensorBoard | Orienté courbes d'entraînement, or le projet n'entraîne pas. |
| Fichiers JSON seuls | Conservés, mais sans comparaison entre exécutions. |

## Décision

Archiver le checkpoint natif avec son empreinte et enregistrer les évaluations lancées explicitement avec `--mlflow`.

## Conséquences

- Aucune vidéo n'est envoyée à MLflow.
- Le registre décrit un modèle de référence, pas un modèle entraîné par l'équipe.
