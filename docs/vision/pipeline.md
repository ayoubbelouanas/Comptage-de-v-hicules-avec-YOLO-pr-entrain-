# Pipeline vidéo OpenCV et YOLO26n

Pour essayer les callbacks ensemble, utiliser [demo_vision_integration.py](../../scripts/demo_vision_integration.py) avec le [profil CPU](../../configs/vision_cpu.toml). Les [mesures d’optimisation](optimization.md) précisent les différences entre le chronométrage des composants et celui de `process_video`.

Une vidéo est une succession d’images. Le [pipeline](../../monprojet/pipeline.py) les lit une à une, appelle le [détecteur](detection.md) et transmet chaque résultat à l’appelant. Le [suivi ByteTrack](tracking.md) est facultatif. **Le comptage des véhicules uniques reste à développer.** Une voiture présente pendant cinq images peut produire cinq observations.

## Parcours d’une image

```mermaid
flowchart TD
    Input["MP4 local"] --> Reader["VideoCapture et métadonnées"]
    Reader --> Load["Chargement unique du détecteur"]
    Load --> Read["Image BGR suivante"]
    Read --> Infer["VehicleDetector.detect"]
    Infer --> Mode{"Suivi activé ?"}
    Mode -->|Oui| Tracker["VehicleTracker.update · mêmes détections"]
    Mode -->|Non| Result["FrameResult · détections, pistes et temps vidéo"]
    Tracker --> Result
    Result --> View{"Aperçu ou MP4 demandé ?"}
    View -->|Oui| Draw["Copie annotée ou brute"]
    Draw --> Output["VideoWriter et aperçu si demandés"]
    Output --> Events["Résultat et progression"]
    View -->|Non| Events
    Events -->|Continuer| Read
    Events -->|Limite ou arrêt demandé| Close["Fermeture et contrôle de la sortie"]
    Read -->|Fin du flux| Close
    Close --> Summary["VideoSummary"]
```

La première image est décodée à l’ouverture pour valider le fichier et sert ensuite d’image zéro. Il n’y a ni retour au début ni seconde inférence. Les données métier restent indépendantes d’OpenCV et d’Ultralytics.

## Utilisation en Python

### Lire les métadonnées sans charger YOLO

```python
from monprojet.config import CLIPS_DIR
from monprojet.pipeline import open_video

path = CLIPS_DIR / "12133151-hd_1280_720_60fps.mp4"
with open_video(path) as (metadata, frames):
    print(metadata.to_dict())
    first = next(frames)
    print(first.shape)
```

`open_video(video_path: Path)` est un gestionnaire de contexte. Il fournit un couple `(VideoMetadata, Iterator[Frame])`. Le bloc `with` libère le lecteur même si l’appelant s’arrête à la première image. Consommer l’itérateur dans ce bloc uniquement.

### Recevoir les observations au fil de l’eau

```python
from monprojet.config import AppConfig, CLIPS_DIR
from monprojet.contracts import FrameResult
from monprojet.pipeline import process_video

def show(result: FrameResult) -> None:
    print(result.frame_index, result.timestamp_seconds, len(result.detections))

config = AppConfig(
    video_path=CLIPS_DIR / "12133151-hd_1280_720_60fps.mp4",
    max_frames=5,
)
summary = process_video(config, on_frame=show)
print(summary.to_dict())
```

`process_video(config, *, detector=None, tracking=False, on_start=None, on_frame=None, on_preview=None, on_progress=None) -> VideoSummary` exécute le traitement. Les [signatures typées](../contrats-interfaces.md#5-interfaces-des-modules-de-vision) détaillent les arguments. L’import du module n’ouvre aucune vidéo.

| Interface | Rôle |
| --- | --- |
| `Detector.load() -> None` | Préparer le détecteur une fois par traitement. Le modèle reste en cache si la même instance de `VehicleDetector` est réutilisée. |
| `Detector.detect(frame: Frame) -> tuple[Detection, ...]` | Recevoir les observations d’une seule image. Un double de test peut implémenter ces deux méthodes sans poids réels. |
| `on_start(metadata)` | Lire les caractéristiques de la source avant le chargement du détecteur. |
| `on_preview(index, image)` | Recevoir une copie NumPy BGR de l’image, après son éventuelle écriture. |
| `on_frame(result)` | Recevoir les données sans pixels. Un retour `False` termine après l’image courante. Un retour `None` ou `True` laisse continuer. |
| `on_progress(progress)` | Recevoir un instantané après chaque image, puis un dernier événement de clôture portant le même index que la dernière image. |

Les rappels synchrones permettent de consommer immédiatement chaque résultat et de renvoyer un bilan unique à la fin. La boucle attend le retour du consommateur. Elle ne conserve ni liste d’images ni liste de résultats. Un consommateur qui décide de garder les aperçus reste responsable de la mémoire utilisée.

## Métadonnées, index et temps vidéo

OpenCV fournit la largeur et la hauteur en pixels, la cadence source et un nombre d’images déclaré. Les dimensions doivent être entières et positives, la cadence finie et strictement positive. Une valeur incorrecte provoque une erreur de lecture. Le nombre d’images devient `None` s’il est absent, non positif, non fini ou fractionnaire. La durée estimée reste alors inconnue. Le nombre déclaré ne sert jamais de condition d’arrêt.

Les images sont des tableaux BGR `uint8` de forme `(hauteur, largeur, 3)`. Les dimensions doivent rester constantes. L’index part de zéro. Pour une vidéo à cadence constante, `timestamp_seconds = frame_index / fps`. À 25 images/s, les index 0, 1 et 2 correspondent à 0, 0,04 et 0,08 s. Trois images couvrent 0,12 s de vidéo.

Sur les cinq premières images des quatre clips avec le moteur FFmpeg, `CAP_PROP_POS_MSEC` commence à zéro et avance d’environ 16,683 ms ou 40 ms selon la source. Le calcul par index conserve la cadence déclarée non arrondie et évite les horodatages manquants ou non monotones de certains lecteurs. Pour une vidéo à cadence variable, il ne reproduit pas nécessairement le temps de présentation réel. Cette version cible les vidéos à cadence constante.

### Progression et arrêt

`VideoProgress` fournit `frame_index`, `processed_frames`, `total_frames`, `percentage`, `elapsed_seconds`, `load_seconds`, `detection_seconds`, `tracking_seconds` et `stop_reason`. Le total de progression est le minimum des valeurs disponibles parmi `frame_count` et `max_frames`. Sans les deux, le nombre traité reste disponible et le pourcentage est inconnu. Avant clôture, le pourcentage est plafonné à 99 %.

| Motif final | Condition | Pourcentage final |
| --- | --- | --- |
| `end_of_stream` | Le lecteur cesse de fournir des images après au moins une image valide. | 100 % |
| `max_frames` | La limite configurée est atteinte sans lire une image supplémentaire, même si le fichier se termine exactement à cet endroit. | 100 % |
| `consumer` | `on_frame` renvoie `False`, y compris si la limite est atteinte au même instant. | `None` |

Le motif vaut `None` sur les événements intermédiaires. Utiliser `on_frame` pour agréger les observations. L’événement final de progression ne décrit aucune nouvelle image.

## Annotation et écriture

Sans `output_path` ni aperçu, aucun dessin ni encodage. Sinon, `annotate` dessine une boîte, la classe et le score sur une copie. Avec `annotate=False`, la copie reste brute. Avec `tracking=True`, `annotate_tracks` remplace `annotate` pour montrer uniquement les pistes confirmées associées sur cette image, leur identifiant et le centre inférieur. Aucune ligne de comptage n’est tracée.

Pour écrire un MP4, choisir un nom libre dans un dossier existant sous `results/`. Le pipeline refuse les destinations existantes, les liens en destination et les dimensions impaires pour éviter un rognage par le codec. Il contrôle l’espace libre à l’ouverture et avant chaque écriture. La réserve choisie est de 64 Mio plus une image BGR brute. Cette marge ne garantit pas que le disque suffira pour un long flux compressé.

Le pipeline réserve un fichier temporaire exclusif dans le même dossier. `VideoWriter` utilise le code FourCC configuré, par défaut `mp4v`, les dimensions et la cadence source. Après fermeture, le pipeline vérifie l’ouverture, la première image, les dimensions, le nombre annoncé d’images et la cadence avec une tolérance absolue de 0,01 image/s. La sortie doit donc exposer un nombre d’images vérifiable. Le fichier est ensuite publié localement sans remplacer une destination apparue entre-temps. Windows utilise un renommage sans écrasement, les autres plateformes un lien physique puis le retrait du nom temporaire. Le système de fichiers doit prendre en charge cette opération.

En cas d’échec avant publication, le fichier temporaire est retiré après libération de l’encodeur. Un arrêt volontaire du consommateur conserve l’extrait valide. Un échec du dernier rappel après publication laisse le MP4 déjà finalisé. La vidéo générée contient uniquement les images, sans piste audio.

## Erreurs et limites

Une `PipelineError` indique l’étape, un message et l’index lorsque celui-ci est disponible. La cause Python est conservée. Les étapes sont `config`, `read`, `model`, `detect`, `track`, `annotate`, `write` et `callback`. Les blocs de fermeture libèrent les ressources en cas de succès, d’arrêt ou d’exception.

Une première image illisible est une erreur. Après le premier succès, `read()` peut renvoyer `False` à la fin du flux ou sur certains défauts de décodage. OpenCV ne permet pas toujours de les distinguer. Une exception explicite ou une image annoncée valide mais mal formée reste une erreur. Comparer le nombre traité avec le nombre déclaré peut aider au diagnostic, sans prouver une corruption.

## Mesures de performance

Les chronomètres utilisent `time.perf_counter()`. La cadence source décrit la vidéo. La cadence de traitement mesure le travail effectué sur la machine.

- `load_seconds` mesure l’appel à `load()`, y compris les imports différés lorsque le modèle est chargé pour la première fois.
- `detection_seconds` cumule les appels à `detect`, préparation, inférence et conversion comprises. Le premier appel peut inclure l’initialisation du prédicteur.
- `tracking_seconds` cumule les appels à `VehicleTracker.update`, adaptation et contrôles compris. Il vaut zéro lorsque le suivi est désactivé. La création du tracker fait partie du temps global de traitement.
- `VideoSummary.elapsed_seconds` inclut ouverture, lecture, détection, suivi éventuel, production des résultats, annotation et écriture éventuelles, fermeture, contrôle de sortie et rappels synchrones en cours de traitement. Le chargement du modèle et le dernier rappel de clôture sont exclus. Un consommateur lent réduit donc la cadence mesurée.
- `VideoSummary.processing_fps` vaut le nombre traité divisé par ce temps. Le temps total du script englobe l’appel complet, chargement et dernier rappel compris. `duration_seconds` est la durée représentée par les images à la cadence source.

## Commandes testées

Depuis la racine du dépôt, avec l’environnement de validation. Le premier essai n’enregistre rien. Pour répéter le second, choisir un autre nom si le MP4 existe déjà.

```powershell
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_video --video data/clips/12133151-hd_1280_720_60fps.mp4 --max-frames 20
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_video --video data/clips/12133151-hd_1280_720_60fps.mp4 --max-frames 10 --output results/demo_detection_video.mp4
```

Le [script](../../scripts/demo_video.py) accepte aussi `--confidence`, `--device`, `--image-size` et `--no-annotate`. Les chemins relatifs sont résolus à partir de la racine du projet.

### Essais réels sur CPU en détection seule

Windows, Python 3.12.6, OpenCV 4.13.0.92, Ultralytics 8.4.63, PyTorch 2.12.1+cpu. YOLO26n en mode de bout en bout, seuil 0,25, taille cible 640. Les quatre sources sont en 1 280 × 720 pixels. Les durées sont estimées à partir des métadonnées OpenCV.

| Clip dans `data/clips/` | Images/s source | Images annoncées | Durée estimée |
| --- | ---: | ---: | ---: |
| `12133151-hd_1280_720_60fps.mp4` | 59,940060 | 1 849 | 30,847 s |
| `13638303_1280_720_25fps.mp4` | 25 | 2 043 | 81,720 s |
| `19310840-hd_1280_720_25fps.mp4` | 25 | 1 716 | 68,640 s |
| `3779621-hd_1280_720_60fps.mp4` | 59,940060 | 7 227 | 120,570 s |

Les tests d’intégration ont utilisé les cinq premières images de chaque clip, sans sortie vidéo. Les quatre essais partagent le même modèle, chargé en 7,224 s au premier essai. La mesure de détection inclut ici la copie et la comparaison de l’image qui vérifient son intégrité dans le test.

| Clip | Images traitées | Observations de voitures | Détection cumulée | Traitement hors chargement | Images/s traitées |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12133151 | 5 | 18 | 0,684 s | 0,797 s | 6,274 |
| 13638303 | 5 | 26 | 0,500 s | 0,576 s | 8,681 |
| 19310840 | 5 | 15 | 0,427 s | 0,531 s | 9,418 |
| 3779621 | 5 | 44 | 0,411 s | 0,475 s | 10,518 |

Aucune observation de moto, bus ou camion dans ces quatre extraits de cinq images. Les deux démonstrations suivantes reprennent le début du premier clip dans des processus séparés.

| Essai | Images | Voitures | Motos | Bus | Camions | Chargement | Détection | Traitement | Temps total | Images/s traitées |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sans sortie | 20 | 91 | 0 | 0 | 3 | 6,416 s | 1,707 s | 1,836 s | 8,252 s | 10,89 |
| MP4 annoté | 10 | 40 | 0 | 0 | 0 | 6,877 s | 1,029 s | 1,378 s | 8,256 s | 7,26 |

Les dix images de `results/demo_detection_video.mp4` ont été relues avec OpenCV. La sortie mesure 457 660 octets, conserve 1 280 × 720 pixels et affiche 59,94 images/s, soit environ 0,167 s. Le fichier est ignoré par Git. Les deux exécutions ont des longueurs différentes et ne permettent pas d’isoler le coût de l’encodage.

Ces observations portent sur des extraits très courts et partiellement communs. Elles ne mesurent ni le nombre de véhicules uniques, ni la précision du modèle, ni les performances sur les vidéos entières.

### Tests automatisés

```powershell
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_pipeline.py -k "not TestIntegration and not TestVideoTracking" -v -p no:cacheprovider
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_pipeline.py -k "TestIntegration or TestVideoTracking" -v -s -p no:cacheprovider
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_config.py tests/test_contracts.py tests/test_detector.py tests/test_pipeline.py tests/test_tracker.py -v -p no:cacheprovider
```

Les [tests du pipeline](../../tests/test_pipeline.py) utilisent des doubles, de petites images synthétiques et une boucle réelle d’encodage et de lecture sans YOLO. Les quatre tests `TestIntegration` en détection seule et les quatre tests `TestVideoTracking` en suivi ont besoin des fichiers locaux et sont signalés comme ignorés si les ressources manquent. Le message FFmpeg `moov atom not found` peut apparaître pour le fichier volontairement corrompu du test de lecture.

## Activer ByteTrack

```python
from monprojet.config import AppConfig, CLIPS_DIR
from monprojet.pipeline import process_video

def show_ids(result):
    print(result.frame_index, [v.track_id for v in result.tracked_vehicles])

config = AppConfig(video_path=CLIPS_DIR / "12133151-hd_1280_720_60fps.mp4", max_frames=30)
summary = process_video(config, tracking=True, on_frame=show_ids)
```

Le mode par défaut reste la détection seule. Chaque appel avec suivi crée un tracker propre à la vidéo. Le même tuple de détections est transmis à ByteTrack puis inclus dans `FrameResult`. Chaque image, même vide, fait avancer le suivi. Les rappels et la fermeture des ressources restent identiques dans les deux modes. Une interruption volontaire termine cette session.

Le callback `on_frame` reçoit simultanément `detections` et `tracked_vehicles`. Ne pas les apparier par position dans les tuples. Certaines détections n’ont pas de piste confirmée et les boîtes suivies sont ajustées par Kalman. Voir les [essais de suivi sur les quatre clips](tracking.md) et le [script de démonstration](../../scripts/demo_tracking.py).
