# ADR 007 : Taille des morceaux pour la recherche sémantique

Date : 07/12/2026 · Auteurs : Younes LAKBAB

## Contexte

MaintAI utilise des embeddings pour retrouver les passages
pertinents dans les documents de maintenance. Il faut choisir
une taille de morceaux et un chevauchement permettant
d'obtenir une recherche précise tout en limitant le coût
de traitement du LLM lors de la séance 11.

## Options étudiées

1. **30 mots, chevauchement de 10 mots** :
   - Nombre de morceaux : 118.
   - Durée de construction de l'index : 48 secondes.
   - hit@1 = 0.53 ; hit@3 = 0.80.
   - Avantage : passages courts, moins de texte à traiter
     par le LLM.
   - Inconvénient : perte possible de contexte et nombre
     important de vecteurs.

2. **60 mots, chevauchement de 15 mots** :
   - Nombre de morceaux : 55.
   - Durée de construction de l'index : 44 secondes.
   - hit@1 = 0.53 ; hit@3 = 0.87.
   - Avantage : compromis entre précision et contexte.
   - Inconvénient : le classement du premier résultat
     reste moins performant.

3. **150 mots, chevauchement de 30 mots** :
   - Nombre de morceaux : 22.
   - Durée de construction de l'index : 32 secondes.
   - hit@1 = 0.67 ; hit@3 = 0.87.
   - Avantage : meilleure conservation du contexte,
     meilleur hit@1 et construction plus rapide de l'index.
   - Inconvénient : davantage de texte à transmettre au LLM.

## Décision

Nous retenons des morceaux de 150 mots avec un
chevauchement de 30 mots.

Cette configuration offre le meilleur hit@1 (0.67)
et un hit@3 de 0.87, tout en réduisant le nombre de
morceaux de 118 à 22 par rapport à la première option.

Elle constitue donc le meilleur choix parmi les
configurations expérimentées pour notre corpus.

## Conséquences

Cette décision facilite la recherche de passages
pertinents, réduit le nombre de vecteurs stockés et
accélère la construction de l'index.

En revanche, lors de la séance 11, le LLM devra traiter
jusqu'à 450 mots pour trois morceaux, contre 90 mots
avec des morceaux de 30 mots.

Cela pourrait augmenter le temps de réponse et la
consommation des ressources.

Il faudra surveiller le temps de génération, la
consommation de mémoire et la pertinence des réponses
produites par le LLM.