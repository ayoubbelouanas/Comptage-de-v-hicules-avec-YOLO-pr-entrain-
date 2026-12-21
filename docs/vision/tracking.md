# Suivre les véhicules avec ByteTrack

La [validation approfondie](optimization.md) complète les premiers essais ci-dessous. Elle compare les deux seuils avec et sans fusion des scores, la durée de rétention et les votes de classe hors ligne. Les sorties publiques restent brutes.

YOLO répond à la question « Où sont les véhicules dans cette image ? ». ByteTrack cherche ensuite à relier chaque boîte à une piste déjà visible. Une même voiture observée sur dix images peut produire dix détections et conserver un seul identifiant. Une occultation peut aussi lui faire perdre cet identifiant. **Le nombre d’identifiants distincts ne donne pas le nombre de véhicules ni de passages.**

## Circuit des données

```mermaid
flowchart TD
    Video["OpenCV · image BGR"] --> Detect["VehicleDetector.detect · un seul appel"]
    Detect --> Obs["Tuple de Detection"]
    Obs --> Result["FrameResult"]
    Obs -->|Suivi activé, même si le tuple est vide| Boxes["Boxes · xyxy, score, classe"]
    Boxes --> Track["BYTETracker.update · prédiction et association"]
    Track -->|Observation associée et piste confirmée| Visible["TrackedVehicle · ID et centre inférieur"]
    Track -->|Piste perdue ou non confirmée| Internal["État interne du tracker"]
    Visible --> Result
    Result --> Callback["on_frame · résultats structurés"]
    Result --> Preview["Annotation, aperçu ou MP4 facultatifs"]
```

Les [contrats](../contrats-interfaces.md) restent indépendants d’Ultralytics. Le [pipeline](pipeline.md) appelle le [détecteur](detection.md) puis le [tracker](../../monprojet/tracker.py) sans utiliser `model.track()`. Les mêmes détections alimentent le suivi et `FrameResult.detections`.

## Décisions prises pour la partie vision

Ces choix ont été appliqués de manière autonome, sans validation collective.

- Le paramètre `tracking=False` de `process_video` conserve le comportement historique. Passer `tracking=True` pour créer une session neuve par vidéo.
- Utiliser directement le ByteTrack installé. Seule la gestion du compteur d’identifiants est spécialisée pour isoler les sessions.
- Transmettre aux autres modules les seules pistes confirmées associées à une détection courante. Conserver les détections brutes dans un champ séparé.
- Conserver les classes courantes sans vote temporel, le centre inférieur comme point de référence, la cadence constante et le seuil YOLO provisoire de 0,25.
- Ne conserver aucune trajectoire pour le dessin. La démonstration garde par ID la longueur, le dernier index et la dernière classe, sans archiver les images.

## API et exemple pédagogique

| Signature | Fonction |
| --- | --- |
| `VehicleTracker(config: TrackerConfig, fps: float, *, width: int, height: int)` | Initialise le moteur et vérifie les dimensions et la cadence de la source. |
| `update(detections: tuple[Detection, ...], frame_index: int, timestamp_seconds: float) -> tuple[TrackedVehicle, ...]` | Avance d’une seule image et retourne les observations suivies. |
| `reset() -> None` | Vide la session. Réutiliser les mêmes dimensions et FPS, sinon recréer le tracker. |
| `annotate_tracks(frame, vehicles, *, show_point=True)` | Fonction de `monprojet.detector` qui dessine sur une copie BGR et peut masquer le point de référence. |

Exemple synthétique à 25 images/s, sans poids YOLO. La voiture est cachée pendant une image.

```python
from monprojet.config import TrackerConfig
from monprojet.contracts import Detection
from monprojet.tracker import VehicleTracker

tracker = VehicleTracker(TrackerConfig(), 25.0, width=320, height=180)
car = Detection(2, "car", 0.90, (10.0, 25.0, 50.0, 60.0))
first, = tracker.update((car,), 0, 0.0)
assert first.reference_point == (30.0, 60.0)
assert tracker.update((), 1, 0.04) == ()
again, = tracker.update((car,), 2, 0.08)
assert again.track_id == first.track_id
tracker.reset()
```

Ce cas simple illustre une récupération possible. En circulation dense, deux véhicules proches peuvent être confondus. Les index commencent à zéro et doivent se suivre. Le temps vidéo doit correspondre à `frame_index / fps` avec une tolérance absolue de 1 µs et un temps initial nul.

## Adaptation à Ultralytics 8.4.63

Les fichiers contrôlés dans l’installation sont `trackers/byte_tracker.py`, `trackers/basetrack.py`, `trackers/utils/stracks.py`, `trackers/utils/matching.py`, `trackers/utils/kalman_filter.py` et `cfg/trackers/bytetrack.yaml`. L’affectation utilise `lap.lapjv` de lap 0.5.13. Ces détails internes devront être vérifiés lors d’un changement de version.

1. L’adaptateur construit un tableau NumPy `float32` de forme `(N, 6)`, dans l’ordre `x1, y1, x2, y2, confiance, classe`. Sans détection, la forme reste `(0, 6)`.
2. `Boxes(data, (height, width))` expose `conf`, `cls`, le filtrage par masque et `xywh`. Pour la boîte de l’exemple, le centre vaut (30, 42,5), la largeur 40 et la hauteur 35. Les coordonnées restent en pixels source.
3. Le constructeur installé est `BYTETracker(args)`. Les attributs de `TrackerConfig` sont directement compatibles. L’appel `update(boxes)` suffit pour les boîtes rectangulaires. Aucune image ni caractéristique visuelle supplémentaire n’est requise.
4. Chaque ligne activée contient huit valeurs `x1, y1, x2, y2, track_id, score, classe, index`. Le dernier index est local au groupe de confiance, car `parse_bboxes` le crée après séparation des détections fortes et faibles. Une sortie vide peut être de forme `(0,)`.
5. Avant conversion, l’adaptateur contrôle forme, finitude, identifiant entier positif et unique, score, classe et correspondance avec une observation du groupe courant. Une même observation ne peut alimenter deux pistes. La boîte filtrée est bornée à l’image et doit rester de dimensions positives.

Une incohérence lève `PipelineError` à l’étape `track` en conservant la cause Python. Une entrée invalide rejetée avant l’association peut être corrigée. Si le moteur a pu avancer avant l’échec, il faut réinitialiser la session avant de repartir à zéro.

### Prédiction et association

Le filtre de Kalman estime le centre de la boîte, son rapport largeur/hauteur, sa hauteur et leurs vitesses. Il prédit leur évolution, puis corrige l’estimation avec la nouvelle observation. La boîte suivie peut donc différer légèrement de celle de YOLO.

L’IoU est le rapport entre la surface d’intersection de deux boîtes et leur surface d’union. ByteTrack construit des coûts à partir de ce recouvrement puis cherche des associations entre pistes et observations. Le profil installé suit les règles suivantes.

| Paramètre | Valeur | Effet |
| --- | ---: | --- |
| `tracker_type` | `bytetrack` | Moteur de suivi. |
| `track_high_thresh` | 0,25 | Première association pour les scores supérieurs ou égaux à ce seuil, avec les pistes actives et perdues. |
| `track_low_thresh` | 0,10 | Seconde association pour les scores strictement entre les deux seuils et les pistes actives encore sans correspondance. |
| `new_track_thresh` | 0,25 | Seuil de création parmi les observations fortes non affectées. Une observation faible seule ne crée pas de piste. |
| `match_thresh` | 0,80 | Limite de coût de la première association. La seconde utilise 0,50 dans cette version. |
| `fuse_score` | `True` | Combine le score et l’IoU dans le coût des deux associations. |
| `track_buffer` | 30 | Nombre d’images utilisé pour décider du retrait des pistes perdues. |

**Pourquoi les observations faibles n’ont-elles rien changé ici ?** Dans cette version, `fuse_score` produit le coût `1 - IoU × confiance`. À 0,20 de confiance, même un recouvrement parfait donne 0,80. Ce coût dépasse la limite de 0,50 de la seconde association. Toute confiance inférieure à 0,25 pose le même problème. Le contrôle synthétique à boîte identique confirme l’absence d’association à 0,20 avec la fusion active et son succès sans fusion. Les essais vidéo conservent tous la fusion active. Ce constat dépend de la version et des réglages.

### Cycle de vie et identifiants

- Une piste créée dès la première image peut être publiée immédiatement. Une piste créée plus tard attend une confirmation. Des numéros peuvent donc manquer dans les sorties publiques.
- À chaque appel, même avec `()`, le moteur avance. Une piste active non associée devient perdue. Le filtre peut continuer à la prédire, mais aucune position prédite seule n’est envoyée à l’appelant.
- Une observation forte compatible peut réactiver une piste perdue avec son ID. Le moteur marque pour retrait les pistes dont l’écart au dernier index observé dépasse `max_frames_lost`. La recherche d’association précède ce contrôle. Le seuil n’est donc pas une garantie de durée exacte de récupération.
- Ici, `max_frames_lost = args.track_buffer` sans multiplication par les FPS. Trente images représentent environ 1,20 s à 25 images/s et 0,50 s à 59,94 images/s. Les FPS du constructeur servent à la cohérence temporelle du contrat.
- Le coût d’association n’impose pas l’égalité des classes. La classe et la confiance sont mises à jour avec l’observation courante. Le test synthétique voiture puis camion sur la même boîte conserve l’ID et modifie la classe.

Dans l’implémentation native, `BaseTrack._count` est partagé. Le constructeur et `reset()` passent par `reset_id()`. L’adaptateur crée une sous-classe de `STrack` propre à chaque session et spécialise `next_id()` et `reset_id()`. ByteTrack décide toujours quand activer une piste. Le compteur global de la bibliothèque reste intact. Deux sessions peuvent donc chacune avoir un ID 1. Les tests alternent les appels et réinitialisent une session pendant que l’autre continue. Une même instance doit rester séquentielle, sans mise à jour concurrente. Aucun test de charge multithread n’a été réalisé.

## Démonstration locale

Depuis la racine du dépôt, sous PowerShell. Le script accepte aussi `--device`, `--image-size` et `--no-annotate`. Choisir un nom de sortie libre pour répéter une commande avec écriture.

```powershell
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_tracking --video data/clips/12133151-hd_1280_720_60fps.mp4 --max-frames 60 --confidence 0.10
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_tracking --video data/clips/12133151-hd_1280_720_60fps.mp4 --max-frames 60 --confidence 0.10 --output results/demo_tracking.mp4
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_tracking --video data/clips/12133151-hd_1280_720_60fps.mp4 --max-frames 60 --confidence 0.10 --output results/demo_tracking_ids.mp4
```

Les trois exécutions sur les images 0 à 59 donnent 711 observations YOLO, 238 observations suivies et 10 ID publiés. Les longueurs par ID sont `{1:55, 2:59, 3:50, 4:1, 8:10, 9:23, 12:26, 24:3, 31:4, 38:7}`. On observe 25 interruptions suivies d’un retour, 54 images d’absence cumulées par ID et 14 changements de classe.

| Exécution | Chargement YOLO | Détection | Suivi | Traitement | Total | Images/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sans sortie | 7,469 s | 5,332 s | 0,1246 s | 6,000 s | 13,470 s | 10,00 |
| Premier MP4 | 8,090 s | 5,286 s | 0,1271 s | 6,814 s | 14,905 s | 8,81 |
| MP4 avec libellés espacés | 7,154 s | 5,648 s | 0,1284 s | 7,202 s | 14,358 s | 8,33 |

Le premier fichier mesure 2 837 324 octets. Un chevauchement de libellés sur des véhicules éloignés a conduit à déplacer les étiquettes en hauteur quand l’espace le permet. La sortie recommandée `results/demo_tracking_ids.mp4` mesure 2 908 634 octets. OpenCV a relu les 60 images de chaque fichier à 1 280 × 720 et 59,94 images/s, soit environ une seconde. L’image d’index 13 a été contrôlée visuellement avant et après correction. Les deux fichiers sont ignorés par Git.

## Essais sur quatre extraits

Environnement Windows, Python 3.12.6, NumPy 2.4.4, OpenCV 4.13.0.92, PyTorch 2.12.1+cpu et YOLO26n de bout en bout. Taille cible 640, classes 2, 3, 5, 7 et limite de 300 prédictions. Le seuil IoU de détection 0,45 reste inactif pour la NMS classique. Les mesures utilisent `perf_counter` et les [conventions du pipeline](pipeline.md#mesures-de-performance). Le débit exclut le chargement YOLO. Le temps de suivi inclut l’adaptation et la conversion. Chaque essai utilise une session neuve, sans écriture vidéo.

Les tests d’intégration ont utilisé les images 0 à 29 de chaque fichier de `data/clips/`, au seuil 0,25. Le modèle a été chargé une seule fois pour ces quatre clips. Toutes les sources ont une résolution de 1 280 × 720.

| Clip | FPS source | Détections | Observations suivies | ID | Interruptions | Changements de classe | Détection (s) | Suivi (s) | FPS traités |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12133151 | 59,94 | 148 | 126 | 8 | 9 | 2 | 2,718 | 0,0545 | 8,64 |
| 13638303 | 25 | 133 | 124 | 6 | 4 | 0 | 2,606 | 0,0500 | 10,66 |
| 19310840 | 25 | 94 | 93 | 4 | 0 | 0 | 2,655 | 0,0410 | 10,29 |
| 3779621 | 59,94 | 251 | 232 | 12 | 5 | 0 | 2,583 | 0,0739 | 10,64 |

Une observation suivie correspond à un couple (image, ID) publié. La longueur d’une piste est son nombre d’images observées, interruptions exclues. Une interruption désigne au moins une image absente entre deux apparitions du même ID. Une disparition sans retour n’est pas incluse. Un changement de classe compare deux observations successives d’un même ID, même séparées par une interruption.

## Comparaison des seuils

Deux extraits de réglage, images 0 à 89 de `12133151-hd_1280_720_60fps.mp4` et `3779621-hd_1280_720_60fps.mp4`. Chacun dure environ 1,50 s. Seul le seuil YOLO change. L’ordre des essais est A puis B sur le premier clip et B puis A sur le second. Pour reproduire les statistiques avec le script, passer `--max-frames 90` et successivement `--confidence 0.25` et `--confidence 0.10`, sans `--output`.

| Clip | Seuil | Images | YOLO | Suivies | ID | Longueur min / médiane / max | Interruptions | Détection (s) | Suivi (s) | FPS traités |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 12133151 | A · 0,25 | 90 | 466 | 390 | 17 | 1 / 10 / 89 | 27 | 7,799 | 0,1753 | 10,46 |
| 12133151 | B · 0,10 | 90 | 1 055 | 390 | 17 | 1 / 10 / 89 | 27 | 7,687 | 0,1881 | 10,88 |
| 3779621 | A · 0,25 | 90 | 765 | 705 | 21 | 1 / 23 / 87 | 30 | 7,764 | 0,2192 | 10,70 |
| 3779621 | B · 0,10 | 90 | 2 209 | 705 | 21 | 1 / 23 / 87 | 30 | 7,805 | 0,2611 | 10,64 |

Les tuples de `TrackedVehicle` ont été comparés image par image et sont identiques entre A et B sur chacun des deux clips. Le premier présente 60 images d’absence cumulées par ID et 49 changements de catégorie, le second 183 et 5. Les longueurs détaillées sont identiques aux deux seuils.

| Clip | ID et nombre d’images observées |
| --- | --- |
| 12133151 | `1:77, 2:89, 3:50, 4:1, 8:10, 9:47, 12:26, 24:3, 31:4, 38:7, 45:29, 46:19, 52:3, 57:2, 58:13, 68:8, 77:2` |
| 3779621 | `1:81, 2:77, 3:43, 4:69, 5:25, 6:75, 7:4, 8:54, 9:1, 10:87, 15:15, 18:19, 35:54, 38:23, 41:32, 48:20, 56:12, 63:6, 64:4, 65:1, 68:3` |

**Recommandation provisoire.** Conserver 0,25 avec les paramètres actuels. Le seuil 0,10 ajoute 589 et 1 444 détections dans ces extraits sans changer les pistes publiées. Les temps sont ceux d’un passage par configuration. Ils ne permettent pas de conclure à une différence de vitesse généralisable.

## Tests et limites

```powershell
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_tracker.py -v -p no:cacheprovider
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_pipeline.py -k TestVideoTracking -s -q -p no:cacheprovider
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_config.py tests/test_contracts.py tests/test_detector.py tests/test_pipeline.py tests/test_tracker.py -v -p no:cacheprovider
```

Dans [test_tracker.py](../../tests/test_tracker.py), `TestByteTrack` exerce l’algorithme réel sur des trajectoires synthétiques, sans charger de poids. `TestAdapter` simule le moteur pour provoquer des sorties incohérentes et contrôler les erreurs. [TestVideoTracking](../../tests/test_pipeline.py) utilise le modèle et les quatre clips réels et vérifie un appel au détecteur par image.

Ces extraits courts ne sont pas un jeu indépendant annoté. Une nouvelle piste n’établit pas un changement d’identité confirmé. Aucun score de précision, MOTA, IDF1 ou HOTA n’est déduit. Les variations de classe et les occultations demandent une inspection ciblée.

Le futur compteur pourra lire `result.tracked_vehicles` et comparer les positions d’un même ID dans une session. Le centre inférieur `((x1 + x2) / 2, y2)` approche le contact au sol sur une caméra oblique. Une boîte coupée ou une occultation peut déplacer ce point. Le module de vision ne décide ni du franchissement, ni du sens, ni de la déduplication des passages.
