# ADR 0001 · Détecter avec YOLO26n pré-entraîné, sans fine-tuning

- **Statut** : acceptée
- **Date de la décision** : 26/10/2026 (conception), 14/12/2026 (mise en œuvre)
- **Responsable** : Younes LAKBAB, équipe

## Contexte

Il faut localiser et classer quatre catégories (voiture, moto, bus, camion) sur un poste sans GPU. L'équipe ne dispose d'aucun jeu de boîtes annotées, indispensable à un entraînement supervisé.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **YOLO26n pré-entraîné sur COCO** | Les quatre classes sont déjà couvertes ; 2,4 M de paramètres ; tête de bout en bout sans NMS. Petits objets fragiles, licence AGPL-3.0. |
| YOLO11n / YOLOv8n | Même API, mais mAP plus faible et latence CPU plus élevée d'après la documentation Ultralytics. |
| Variantes s, m, l, x de YOLO26 | Plus précises, mais environ 3 à 23 fois plus lentes sur CPU d'après la même source. |
| Faster R-CNN | Détecteur en deux étapes, plus coûteux sur CPU. |
| Fine-tuning immédiat | Impossible à justifier sans boîtes annotées ni mesure préalable des défauts. |

## Décision

Utiliser `yolo/yolo26n.pt` tel quel, avec les classes COCO 2, 3, 5 et 7 et un seuil de confiance de 0,25. L'empreinte SHA-256 du fichier est vérifiée à chaque chargement.

## Conséquences

- Démarrage immédiat, comportement reproductible.
- La licence AGPL-3.0 d'Ultralytics s'applique au code et aux poids : à respecter avant toute diffusion.
- Sur l'extrait annoté de `19310840`, aucune des 10 motos saisies n'est détectée. Cette décision est à **réexaminer** (variante `s`, fine-tuning) une fois les annotations validées.
