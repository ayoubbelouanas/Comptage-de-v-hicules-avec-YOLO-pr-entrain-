# ADR 0011 · Contrôler la qualité avec pytest, Ruff et GitHub Actions

- **Statut** : acceptée
- **Date de la décision** : 25/12/2026
- **Responsable** : Ayoub BELOUANAS, Mohamed NEJJARI

## Contexte

Quatre personnes modifient le même dépôt depuis des systèmes différents.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **GitHub Actions, Ruff et pytest** | Intégrés au dépôt ; un seul outil rapide pour l'analyse statique. |
| Jenkins | Serveur à administrer. |
| Flake8, isort et Black | Trois outils à configurer. |
| Contrôle manuel | Oublis inévitables. |

## Décision

Sur chaque pull request et chaque envoi sur `main` : installation, `ruff check`, validation DVC et Compose, puis `pytest`.

## Conséquences

- Les tests qui exigent les poids ou les vidéos sont ignorés dans la CI et doivent être lancés sur un poste équipé.
- La CI tourne sous Linux ; un défaut d'encodage propre à Windows n'a été vu que localement.
