# ADR 009 : Choix du seuil d'alerte par le coût

Date : 21/12/2026 · Auteur : Ayoub BELOUANAS

## Contexte

MaintAI doit détecter les pannes tout en limitant les coûts de maintenance.
Le seuil d'alerte influence le nombre de pannes détectées, de pannes
ratées et de fausses alertes.

Les coûts retenus sont :
- Une panne ratée : 10 000 DH.
- Une fausse alerte : 1 500 DH.

Le coût total est calculé selon la formule :

Coût = FN × 10 000 + FP × 1 500

## Options étudiées

Les résultats suivants ont été obtenus sur un jeu de test de 1 000 relevés.

| Critère | Seuil initial | Meilleur F1 | Coût minimal |
|---|---:|---:|---:|
| Seuil | 0,30 | 0,35 | 0,15 |
| Vrais positifs | 102 | 98 | 119 |
| Faux positifs | 62 | 53 | 119 |
| Faux négatifs | 34 | 38 | 17 |
| Rappel | 0,750 | 0,721 | 0,875 |
| Précision | 0,622 | 0,649 | 0,500 |
| F1 | 0,680 | 0,683 | 0,636 |
| Nombre d'alertes | 164 | 151 | 238 |
| Coût total (DH) | 433 000 | 459 500 | 348 500 |

1. Seuil initial de 0,30 : compromis entre rappel et précision,
   mais 34 pannes restent non détectées.

2. Seuil de 0,35 : meilleur score F1 parmi les seuils testés,
   mais davantage de pannes ratées et un coût total plus élevé.

3. Seuil de 0,15 : meilleur rappel parmi ces trois options et
   coût total minimal sur les 19 seuils évalués.

## Décision

Nous retenons le seuil de 0,15, car il minimise le coût total
des erreurs sur notre jeu de test.

Le seuil théorique est de 1 500 / (10 000 + 1 500), soit environ 0,130.
Le seuil empirique retenu est proche de cette valeur.

Le seuil par défaut est désormais configuré à 0,15 dans maintai/config.py.

## Conséquences

Par rapport au seuil initial de 0,30, pour 1 000 relevés :

- Les pannes ratées diminuent de 34 à 17, soit une réduction de 50 %.
- Le rappel augmente de 75 % à 87,5 %.
- Le nombre d'alertes augmente de 164 à 238.
- Les fausses alertes augmentent de 62 à 119.
- Le coût total diminue de 433 000 DH à 348 500 DH.
- L'économie réalisée est de 84 500 DH, soit environ 19,5 %.

Les techniciens devront traiter davantage d'alertes, mais le coût
estimé des erreurs diminue.

Le seuil devra être réévalué si les coûts de maintenance ou la
distribution des données évoluent.