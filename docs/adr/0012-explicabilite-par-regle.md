# ADR 0012 · Expliquer les passages par la règle géométrique

- **Statut** : acceptée
- **Date de la décision** : 25/12/2026
- **Responsable** : Ayoub BELOUANAS

## Contexte

L'utilisateur doit pouvoir contester un passage compté.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **Trace de la décision : positions, distances, ligne, image** | Fidèle, car elle décrit la règle réellement exécutée. |
| Cartes de chaleur du réseau | Expliquent la détection, pas le comptage, et coûtent du calcul. |
| SHAP ou LIME | Nombreuses inférences par image, lecture difficile pour l'utilisateur. |

## Décision

`ExplainedCounter` observe le compteur sans modifier sa décision et conserve la dernière position avant et la première après la ligne. Au plus 20 images de preuve par analyse.

## Conséquences

- Le comptage est identique avec ou sans explication.
- Les erreurs internes de YOLO restent inexpliquées.
