# ADR 000 : [Choisir la taille des morceaux]

Date : [07/12/2026] · Auteurs : [Ayoub BELOUANAS]

## Contexte
La recherche doit retrouver les passages qui répondent aux questions des techniciens, même si la question et le document n’emploient pas exactement les mêmes mots. La taille des morceaux influence la pertinence des résultats, le temps de construction de l’index et la quantité de texte transmise au LLM.

## Options étudiées
1. [30 mots, chevauchement de 10 mots] : les morceaux sont précis et ciblés, mais l’index contient 118 morceaux et prend 67 secondes à construire. Les résultats mesurés sont hit@1 = 0,53 (8/15) et hit@3 = 0,80 (12/15).
2. [150 mots, chevauchement de 30 mots] : les morceaux apportent davantage de contexte et l’index contient seulement 22 morceaux, construit en 35 secondes. Les résultats mesurés sont meilleurs : hit@1 = 0,67 (10/15) et hit@3 = 0,87 (13/15). En revanche, chaque résultat peut contenir davantage d’informations sans rapport direct avec la question.

## Décision
Nous choisissons des morceaux de 150 mots avec un chevauchement de 30 mots. Sur notre corpus et avec notre modèle d’embedding, cette configuration obtient les meilleurs hit@1 et hit@3, tout en construisant l’index le plus rapidement.

## Conséquences
La recherche retrouve plus souvent le bon passage dans nos mesures, et l’index est plus rapide à construire. Le LLM peut recevoir des morceaux plus longs, qui peuvent inclure du contexte inutile ; il faudra surveiller la pertinence des passages transmis et refaire les mesures si le corpus change.
