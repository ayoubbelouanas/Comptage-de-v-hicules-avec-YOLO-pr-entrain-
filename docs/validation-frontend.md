# Validation frontend P3

## Périmètre

Interface Streamlit, sélection automatique ou manuelle du périphérique,
tableau de bord, export CSV et lecture vidéo. Le choix CUDA a été testé par
simulation du matériel dans les tests. Le poste Windows avec RTX 3080 reste
à valider sur matériel réel.

## Tests automatisés

La suite `python -m pytest tests -q` a donné **376 tests réussis** sur le Mac
Intel. Les tests Streamlit couvrent le choix automatique CPU/CUDA simulé,
le forçage CPU, l’affichage des résultats et l’invalidation après modification
d’un paramètre. Les tests CSV couvrent les totaux vides et un franchissement.

Cet essai local sur Mac Intel utilisait Python 3.12, PyTorch 2.2.2,
Torchvision 0.17.2, NumPy 1.26.4 et OpenCV 4.11. Ces versions diffèrent
du profil commun du projet. Les résultats de cet essai restent liés à cet environnement.

## Clip complet

Un essai avec `19310840-hd_1280_720_25fps.mp4` a utilisé le profil rapide
480, le modèle de référence, le suivi et la ligne de l’annotation de
développement. L’export vidéo H.264 et le CSV ont été produits dans un
dossier temporaire puis supprimés.

| Mesure | Résultat |
|---|---|
| Images traitées | 1 716 |
| Débit de traitement | 6,14 images/s |
| Passages sur le clip entier | 89 |
| Sens 1 / sens 2 | 53 / 36 |
| Vidéo lisible sur le web | Oui, encodage H.264 |
| Zone annotée du brouillon | 1 221 images |
| Référence / prédiction sur cette zone | 78 / 74 |
| Erreur absolue sur cette zone | 4 |

L’annotation est un brouillon partiel et signale des erreurs de direction.
Ces chiffres vérifient le parcours technique et donnent un premier écart de
comptage. P2 doit valider les annotations avant de conclure sur la qualité du
modèle. Le total du clip entier couvre davantage d’images que la référence.

Un essai Streamlit automatisé de trois images avec YOLO réel a également
produit un CSV et une vidéo H.264 sur CPU.
