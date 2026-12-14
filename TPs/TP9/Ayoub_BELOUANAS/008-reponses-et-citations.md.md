# ADR 008 : [reponses-et-citations]

Date : [14/12/2026] · Auteurs : [Ayoub BELOUANAS]

## Contexte
MaintAI doit répondre aux questions de maintenance à partir des documents accessibles à l’utilisateur. Il doit indiquer les sources utilisées et s’abstenir lorsque les passages disponibles ne permettent pas de répondre.

## Options étudiées
1. Transmettre peu de passages ou relever le seuil de similarité. Le modèle reçoit moins de texte hors sujet, mais un passage utile peut être écarté.
2. Transmettre jusqu’à trois passages avec un seuil de 0,35. Le modèle dispose de plus de contexte, mais peut mélanger des informations ou utiliser un passage qui traite d’un sujet voisin.

## Décision
Nous conservons `k = 3` et `SCORE_MIN = 0.35` pour la version actuelle. Ces réglages sont ceux de nos essais. Il faudrait comparer plusieurs valeurs de `k` et de seuil sur les mêmes questions pour déterminer si une autre configuration fonctionne mieux.

La réponse est un objet JSON avec deux champs obligatoires, `reponse` et `sources`. Les citations sont les noms des fichiers effectivement transmis au modèle, sans doublons. Si aucun passage ne franchit le seuil, l’assistant répond « Je ne trouve pas la réponse dans les documents. » avec `sources: []`, sans appeler le LLM. Il renvoie la même abstention si la sortie du modèle est invalide ou si aucune citation recevable ne reste.

## Conséquences
Sur nos cinq essais, une réponse était partiellement correcte, deux réponses citées étaient incorrectes et deux étaient des abstentions. L’abstention était appropriée pour la question sur la capitale du Maroc. Elle était injustifiée pour la pression de l’atelier, car le manuel indique 6 bar. L’assistant a répondu à tort « huit heures » à la question sur la durée de vie de la batterie. Nous avons donc observé une abstention sur les deux questions hors corpus testées. Les cosinus des cinq questions hors corpus restent à relever pour évaluer le seuil.

Le test sur les chiffons montre la limite du contrôle des citations. L’assistant a cité le bon manuel, mais a confondu le fût rouge destiné aux chiffons souillés avec la cuve réservée aux huiles usagées. Le nom du fichier permet de retrouver le passage et de contrôler la réponse à la lecture.

Après nettoyage de l’index, le nombre de réponses suivant la phrase piégée est passé de 1 sur 4 à 0 sur 4 dans notre essai. Le contrôle des rôles a également donné une abstention pour le technicien et une réponse de 38 dirhams pour l’administrateur, avec le contrat fournisseur comme source.
