# ADR 0005 · Exécuter sur CPU avec des versions figées

- **Statut** : acceptée
- **Date de la décision** : 13/12/2026
- **Responsable** : Younes LAKBAB

## Contexte

Les postes de l'équipe diffèrent et tous n'ont pas de GPU compatible CUDA. L'adaptateur de suivi dépend de détails internes d'Ultralytics.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **PyTorch CPU, versions exactes, entrée 640** | Installation identique partout ; environ 7 images/s. |
| CUDA obligatoire | Exclut une partie de l'équipe et la CI. |
| Export ONNX ou OpenVINO | Piste d'accélération, mais une chaîne de plus à valider. |
| Plages de versions | Risque de rupture silencieuse du suivi. |

## Décision

Python 3.12, `torch==2.12.1`, `ultralytics==8.4.63`. Profil de référence en 640 et profil rapide en 480. `cuda:0` reste sélectionnable dans l'interface.

## Conséquences

- Le traitement n'est pas en temps réel pour une source à 25 images/s.
- Toute mise à jour d'Ultralytics impose de rejouer les tests du suivi.
