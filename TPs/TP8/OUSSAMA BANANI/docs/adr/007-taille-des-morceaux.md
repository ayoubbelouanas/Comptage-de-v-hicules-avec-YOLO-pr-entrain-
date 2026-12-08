# ADR 007 · Taille des morceaux

Date de l'essai · 07/12/2026

## Contexte

Le découpage influence le nombre de vecteurs à calculer et la probabilité de retrouver le passage contenant la réponse. Deux longueurs sont évaluées sur les 15 questions du corpus.

## Options étudiées

- **30 mots, chevauchement 6**. Passages courts et ciblés. Le découpage peut séparer une consigne du seuil auquel elle s'applique.
- **150 mots, chevauchement 30**. Davantage de contexte par passage et moins de vecteurs pour le même corpus. Un passage peut couvrir plusieurs sujets.

Mesures avec **Double de test lexical (sac de mots sur 256 dimensions)**.

| Taille, chevauchement | Morceaux | Durée (s) | hit@1 | hit@3 |
|---|---:|---:|---:|---:|
| 30, 6 | 103 | 0.027 | 0.20 (3/15) | 0.33 (5/15) |
| 150, 30 | 22 | 0.008 | 0.27 (4/15) | 0.47 (7/15) |

## Décision

Retenir provisoirement 150 mots avec un chevauchement de 30 mots pour la prochaine évaluation. Avec le double lexical, ce réglage passe de 5 à 7 réponses trouvées dans les trois premiers passages et de 3 à 4 au premier rang. Il réduit aussi l'index de 103 à 22 morceaux. La décision de déploiement dépend de la comparaison avec le modèle sémantique du TP.

## Conséquences

Reconstruire l'index pour chaque configuration comparée et suivre hit@1, hit@3, la durée de construction et les questions manquées. Refaire la comparaison après un changement de corpus ou de modèle.
