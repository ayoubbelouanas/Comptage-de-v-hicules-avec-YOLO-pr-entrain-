# ADR 0008 · Versionner les vidéos avec DVC

- **Statut** : acceptée
- **Date de la décision** : 06/12/2026
- **Responsable** : Ayoub BELOUANAS

## Contexte

Les quatre vidéos (96 Mo) et les poids avaient été ajoutés à Git le 15/11/2026. Leur provenance et leur licence ne sont pas confirmées.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **DVC** | Git ne garde qu'une empreinte ; pipeline reproductible avec `dvc repro`. |
| Git seul | Historique alourdi, fichiers binaires diffusés. |
| Git LFS | Stocke les fichiers mais ne décrit pas de pipeline. |
| Dossier partagé | Aucune garantie de version. |

## Décision

Suivre `data/clips` par `data/clips.dvc` et décrire l'évaluation dans `dvc.yaml` et `params.yaml`. Les poids restent hors Git, contrôlés par SHA-256.

## Conséquences

- Aucun stockage distant commun n'est encore configuré : les fichiers se transmettent en privé.
- Les fichiers retirés restent lisibles dans l'historique Git antérieur, sur un dépôt public. Une réécriture de l'historique est à décider en équipe.
