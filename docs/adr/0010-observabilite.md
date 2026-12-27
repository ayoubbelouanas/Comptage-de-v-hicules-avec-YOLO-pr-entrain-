# ADR 0010 · Superviser avec Prometheus, Tempo et Grafana

- **Statut** : acceptée
- **Date de la décision** : 25/12/2026
- **Responsable** : Mohamed NEJJARI

## Contexte

En service, il faut connaître le nombre d'analyses, les échecs, les durées et l'étape fautive, sans exposer les vidéos.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **Prometheus, OpenTelemetry, Tempo et Grafana** | Standards ouverts, auto-hébergés, métriques et traces réunies. |
| Journaux texte | Difficiles à agréger. |
| Pile Elastic | Plus lourde pour un seul service. |
| Offre SaaS | Envoi de données hors du poste. |

## Décision

Exposer quatre familles de métriques sur le port 9100 et une trace par analyse. Les noms de fichiers, identifiants de piste et messages d'erreur bruts sont exclus.

## Conséquences

- Les compteurs repartent de zéro au redémarrage du processus.
- Les traces sont temporaires (24 heures au plus).
