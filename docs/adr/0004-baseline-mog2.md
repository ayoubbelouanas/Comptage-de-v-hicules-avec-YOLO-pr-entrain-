# ADR 0004 · Comparer à une baseline OpenCV MOG2

- **Statut** : acceptée
- **Date de la décision** : 15/12/2026
- **Responsable** : Oussama BANANI

## Contexte

L'étude de conception exige de battre une méthode automatique simple (critère 6).

## Options comparées

| Option | Appréciation |
| --- | --- |
| **Soustraction de fond MOG2 et plus proche centroïde** | Sans apprentissage, disponible dans OpenCV. |
| Différence entre images | Trop sensible au bruit et aux véhicules lents. |
| Comptage manuel | C'est la vérité terrain, pas une baseline automatique. |

## Décision

Conserver le même `LineCounter`, la même ligne et le même point de référence pour que seul le couple détection-suivi change.

## Conséquences

- Comparaison équitable.
- La baseline ne connaît pas les catégories (`unknown`).
- Ses réglages sont initiaux et ne doivent pas être optimisés sur le jeu `test`.
