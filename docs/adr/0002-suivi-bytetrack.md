# ADR 0002 · Suivre les véhicules avec ByteTrack

- **Statut** : acceptée
- **Date de la décision** : 14/12/2026
- **Responsable** : Younes LAKBAB

## Contexte

Des détections indépendantes image par image compteraient plusieurs fois le même véhicule. Il faut un identifiant stable, à faible coût sur CPU.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **ByteTrack** | Mouvement et recouvrement seuls, aucun second réseau ; fourni par Ultralytics ; 3,14 ms par image mesurées. |
| BoT-SORT | Ajoute la compensation du mouvement de caméra et, en option, l'apparence : peu utile avec une caméra fixe. |
| DeepSORT | Exige un réseau de ré-identification supplémentaire. |
| SORT | Ignore les détections de faible confiance. |

## Décision

Utiliser le `BYTETracker` d'Ultralytics 8.4.63 derrière notre adaptateur `VehicleTracker`, qui isole les identifiants de chaque session et contrôle les sorties.

## Conséquences

- Le suivi représente environ 2 % du temps de boucle.
- Avec `fuse_score=True`, les détections sous 0,25 ne sont jamais associées dans cette version : le second passage de ByteTrack est inactif avec nos réglages.
- Les changements d'identifiant restent possibles et ne sont pas mesurés (pas d'identités annotées).
