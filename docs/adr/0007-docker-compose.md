# ADR 0007 · Déployer avec Docker et Docker Compose

- **Statut** : acceptée
- **Date de la décision** : 25/12/2026
- **Responsable** : Ayoub BELOUANAS, Mohamed NEJJARI

## Contexte

L'application associe des bibliothèques natives, un modèle et plusieurs services de supervision.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **Docker Compose** | Un fichier par usage, un seul hôte suffit. |
| Installation manuelle | Conservée pour le développement, peu reproductible. |
| Kubernetes | Surdimensionné pour un prototype sur un seul poste. |

## Décision

Image `python:3.12-slim-trixie`, utilisateur non privilégié, système de fichiers en lecture seule, aucune capacité Linux. Trois fichiers : analyse réelle, démonstration, supervision. Les poids et vidéos sont montés en lecture seule, jamais copiés dans l'image.

## Conséquences

- Les ports sont liés à `127.0.0.1`.
- L'image utilise le CPU uniquement.
