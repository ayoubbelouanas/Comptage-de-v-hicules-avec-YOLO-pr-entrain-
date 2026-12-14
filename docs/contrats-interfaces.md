# Contrats d’interfaces du pipeline vidéo

**Interfaces de vision · Version de travail 0.5 · Base Git `a44c1da`**

L’[exemple exécutable](../scripts/demo_vision_integration.py) branche les consommateurs de résultats, d’aperçus et de progression sur une même session. La [validation CPU](vision/optimization.md) conserve ces contrats. Les votes expérimentaux n’affectent ni la classe publiée ni la confiance YOLO.

[config.py](../monprojet/config.py), [contracts.py](../monprojet/contracts.py), [detector.py](../monprojet/detector.py), [tracker.py](../monprojet/tracker.py) et [pipeline.py](../monprojet/pipeline.py) sont implémentés en Python 3.12. Le pipeline produit des détections et, sur demande, des pistes ByteTrack. Le comptage et les intégrations avec les autres membres restent à développer. Les exemples chiffrés ci-dessous sont fictifs. Les fiches [détection](vision/detection.md), [pipeline vidéo](vision/pipeline.md) et [suivi](vision/tracking.md) rapportent les mesures réelles.

Le [README](../README.md) fixe les classes et les ressources locales. L’[étude de conception](etude-de-conception.md) décrit le franchissement orienté et les objectifs d’évaluation. La présente proposition précise ce que la vision livre à chaque image, avant toute décision de comptage.

## 1. Responsabilités et flux

| Personne | Périmètre | Échange proposé |
| --- | --- | --- |
| 1 · IA et vision | `monprojet/config.py`, `contracts.py`, `detector.py`, `tracker.py`, `pipeline.py` et leurs tests | Accepte les paramètres et la vidéo. Produit les observations, les aperçus facultatifs et le bilan technique. |
| 2 · Comptage et évaluation | `counter.py`, `baseline.py`, `evaluation.py` | Reçoit les pistes dans l’ordre vidéo. Gère ligne, sens, événements, doublons, référence OpenCV et évaluation. |
| 3 · Interface | `ui/app.py` | Fournit les choix utilisateur. Affiche progression, images, résultats, erreurs et, séparément, les statistiques de la personne 2. |
| 4 · MLOps | DVC, MLflow, Docker et CI/CD | Prépare les ressources locales, l’environnement et les contrôles. Peut exploiter la configuration validée et le bilan technique. |

La responsabilité de `export.py` reste à attribuer. L’export CSV utilisera les statistiques agrégées. Aucune dépendance à cet export dans la vision.

```mermaid
flowchart LR
    Ops["P4 · Ressources locales"] -->|MP4 et poids| Pipe["P1 · Pipeline OpenCV"]
    UI["P3 · Interface"] -->|AppConfig| Pipe
    Pipe -->|Image BGR| Det["P1 · YOLO26n"]
    Det -->|Detection| Pipe
    Pipe -.->|Détections existantes| Track["P1 · ByteTrack facultatif"]
    Track -.->|TrackedVehicle| Pipe
    Pipe -->|FrameResult| Count["P2 · Comptage"]
    Pipe -->|Métadonnées, progression et aperçu| UI
    Pipe -->|VideoSummary ou PipelineError| UI
    Count -->|Statistiques| UI
    Pipe -.->|Bilan technique| Ops
```

**Principe d’intégration.** Une seule lecture et une seule inférence par image. Le pipeline appelle les fonctions fournies par l’appelant. Il peut donc fonctionner sans compteur, sans Streamlit et sans service de suivi d’expériences. Les flèches représentent des échanges de données en mémoire, sans transfert réseau.

## 2. Observations et repère commun

Les contrats sont des dataclasses immuables (`frozen=True, slots=True`). Seule `PipelineError` est une exception. Le module importe la table des classes et deux contrôles numériques depuis `config.py`. Ces deux modules utilisent uniquement la bibliothèque standard. Les images restent hors des données métier.

```python
from monprojet.contracts import Detection, TrackedVehicle, FrameResult

detection = Detection(2, "car", 0.91, (300.0, 210.0, 460.0, 350.0))
vehicle = TrackedVehicle(
    class_id=2, class_name="car", confidence=0.91,
    bbox=(302.0, 210.0, 460.0, 349.0),
    track_id=17, frame_index=50, timestamp_seconds=2.0,
)
assert vehicle.reference_point == (381.0, 349.0)
result = FrameResult(50, 2.0, detections=(detection,), tracked_vehicles=(vehicle,))
empty = FrameResult(51, 2.04)
```

`Detection` reçoit les quatre premiers champs du tableau. `TrackedVehicle` hérite de ces champs et ajoute `track_id`, `frame_index` et `timestamp_seconds`. La propriété `reference_point` est calculée à la lecture pour éviter une position incompatible avec la boîte. Elle ne figure pas dans le constructeur.

Les valeurs numériques sortent sous forme de scalaires Python finis. Les coordonnées sont exprimées en **pixels de l’image source décodée**, après annulation de tout redimensionnement ou ajout de marges du modèle. L’origine est le coin supérieur gauche. L’axe x va vers la droite et l’axe y vers le bas. On note `W` la largeur et `H` la hauteur.

| Champ | Type et unité | Validité et signification |
| --- | --- | --- |
| `class_id` | `int`, sans unité | Identifiant COCO conservé parmi 2, 3, 5 et 7. Aucune renumérotation. |
| `class_name` | `str` | Respectivement `car`, `motorcycle`, `bus`, `truck`. Le nom doit correspondre à l’identifiant. Traduction réservée à l’affichage. |
| `confidence` | `float`, sans unité | Score YOLO de l’observation courante, entre 0 et 1 inclus. Le détecteur exige un score strictement supérieur au seuil. Ce champ ne mesure pas la qualité de l’association. |
| `bbox` | `BBox = tuple[float, float, float, float]`, px | Ordre `xyxy = (x1, y1, x2, y2)`, coins supérieur gauche et inférieur droit. Après bornage, `0 ≤ x1 < x2 ≤ W` et `0 ≤ y1 < y2 ≤ H`. Pour une piste, boîte fournie par le suivi sur cette image. |
| `track_id` | `int`, sans unité | Strictement positif, unique dans une image. Stable pour la durée d’une piste dans une exécution. Peut changer après une perte et être réutilisé dans une autre vidéo. |
| `reference_point` | `Point = tuple[float, float]`, px | Couple `((x1 + x2) / 2, y2)` calculé sur la boîte bornée de la piste. |
| `frame_index` | `int`, images | Index de l’image décodée à partir de 0, croissant de 1 par image du flux. Une piste peut être absente de plusieurs images. |
| `timestamp_seconds` | `float`, s | Temps vidéo relatif au début, positif ou nul. Pour les vidéos à cadence constante proposées en V1, `frame_index / fps`, avec le débit source non arrondi. |

Les constructeurs contrôlent les types, la finitude, les bornes inférieures et les dimensions positives. Les dimensions de l’image ne sont pas fournies à `Detection`. Le détecteur borne les coordonnées à `W` et `H`. Le tracker borne les boîtes filtrées par Kalman dans ce même repère. Le constructeur impose un temps nul à l’index zéro. Le pipeline calcule les temps selon la cadence source et incrémente les index à partir de zéro.

Les bords `W` et `H` sont des limites géométriques. Pour dessiner uniquement, arrondir et borner les indices à `W - 1` et `H - 1`. Écarter les boîtes dégénérées, les valeurs non finies et les classes hors périmètre. Une incohérence entre les noms du modèle et la table attendue doit être signalée au chargement.

**Pourquoi le centre inférieur ?** Sur une vue oblique de la chaussée, ce point approche la zone de contact avec la route. À position au sol comparable, la hauteur d’un camion décale davantage le centre géométrique que le bas de sa boîte. Le centre inférieur donne ainsi un repère commun pour une ligne tracée au sol. Une occultation ou une boîte coupée par le bas de l’image peut le déplacer. La personne 2 décidera comment traiter ces cas.

## 3. Configuration et entrées

`AppConfig` et `TrackerConfig` sont des dataclasses immuables avec arguments nommés. La construction vérifie les valeurs et les chemins logiques. Aucun accès aux poids ou aux vidéos à ce stade. Les chemins relatifs partent de `PROJECT_ROOT`, calculé à partir du fichier `config.py`, quel que soit le dossier courant ou l’emplacement du fichier TOML. Les chemins absolus sont acceptés.

| Constante | Valeur relative à la racine |
| --- | --- |
| `MODEL_PATH` | `yolo/yolo26n.pt` |
| `CLIPS_DIR` | `data/clips/` |
| `RESULTS_DIR` | `results/` |

### Paramètres de `AppConfig`

Ces valeurs initiales ne sont pas optimisées expérimentalement. Les noms entre parenthèses dans la dernière colonne sont les arguments prévus pour Ultralytics.

| Champ | Type Python | Défaut | Validation et usage |
| --- | --- | --- | --- |
| `model_path` | `Path` | `MODEL_PATH` | Extension `.pt`. Le détecteur accepte uniquement les poids historiques de `yolo/yolo26n.pt` vérifiés par SHA-256. |
| `confidence_threshold` | `float` | 0,25 | Nombre fini de 0 à 1 inclus (`conf`). |
| `iou_threshold` | `float` | 0,45 | Nombre fini de 0 à 1 inclus (`iou`). S’applique à la suppression des boîtes redondantes (NMS) si active. |
| `image_size` | `int` | 640 | Entier positif en pixels (`imgsz`). Aucun multiple de 32 imposé par la configuration. |
| `device` | `Literal["cpu", "cuda:0"]` | `"cpu"` | CPU ou premier GPU CUDA. La disponibilité du GPU sera vérifiée au chargement, sans changement silencieux. |
| `vehicle_classes` | `tuple[int, ...]` | `(2, 3, 5, 7)` | Sous-ensemble non vide de `VEHICLE_CLASSES`, sans doublon (`classes`). |
| `max_detections` | `int` | 300 | Entier positif, par image (`max_det`). |
| `tracker` | `TrackerConfig` | `TrackerConfig()` | Paramètres ByteTrack détaillés ci-dessous. |
| `video_path` | `Path` ou `None` | `None` | MP4 requis uniquement pour un traitement vidéo. |
| `output_path` | `Path` ou `None` | `None` | Désactive l’écriture si absent. Sinon, MP4 sous `results/`, sans `..`, distinct d’une entrée vidéo obligatoire. |
| `annotate` | `bool` | `True` | Active le dessin pour un aperçu ou une sortie demandée. |
| `max_frames` | `int` ou `None` | `None` | Entier positif ou aucune limite. |
| `fourcc` | `str` | `"mp4v"` | Quatre caractères alphanumériques ASCII. L’encodeur vérifie la disponibilité du codec et conserve la taille et la cadence source. |

Les contrôles numériques refusent les booléens. Les champs de seuil acceptent les nombres Python `int` ou `float`. Un paramètre invalide lève `ValueError`. Une clé inconnue au constructeur lève `TypeError`. Les paramètres de ligne et de sens relèvent du compteur.

### Profil `TrackerConfig`

Le nom de référence `TrackerConfig.config_name` est `"bytetrack.yaml"`. Les sept champs ci-dessous correspondent au profil installé dans `ultralytics/cfg/trackers/bytetrack.yaml` pour Ultralytics 8.4.63. Leur dictionnaire s’obtient avec `dataclasses.asdict(config.tracker)`. Le nom du fichier est une constante de classe, exclue de ce dictionnaire. L’adaptateur utilise les valeurs configurées sans recharger les défauts par-dessus les choix utilisateur.

| Champ | Type | Défaut | Interprétation |
| --- | --- | --- | --- |
| `tracker_type` | `Literal["bytetrack"]` | `"bytetrack"` | Seul tracker pris en charge. |
| `track_high_thresh` | `float` | 0,25 | Seuil de première association. |
| `track_low_thresh` | `float` | 0,10 | Borne basse de la seconde association, strictement inférieure au seuil haut. |
| `new_track_thresh` | `float` | 0,25 | Seuil de création d’une piste. |
| `track_buffer` | `int` | 30 | Nombre d’images de conservation d’une piste perdue, zéro admis. |
| `match_thresh` | `float` | 0,80 | Seuil d’association propre au tracker, distinct de l’IoU de détection. |
| `fuse_score` | `bool` | `True` | Prend en compte la confiance dans l’association. |

Les quatre seuils du tracker doivent être finis dans `[0, 1]`. La [comparaison sur deux extraits](vision/tracking.md#comparaison-des-seuils) conduit à conserver provisoirement `confidence_threshold=0.25`. Avec `fuse_score=True` sur la version installée, les observations de score compris strictement entre 0,10 et 0,25 ne passent pas la limite de coût de la seconde association. Le seuil IoU du détecteur est indépendant de ce mécanisme.

### Exemples de configuration

```python
from dataclasses import replace
from monprojet.config import AppConfig, CLIPS_DIR, TrackerConfig

config = AppConfig(
    video_path=CLIPS_DIR / "13638303_1280_720_25fps.mp4",
    max_frames=50,
    tracker=TrackerConfig(track_buffer=20),
)
trial = replace(config, confidence_threshold=0.10, annotate=False)
assert trial.max_frames == 50 and config.confidence_threshold == 0.25
```

Pour changer les paramètres sans modifier le code, placer par exemple le contenu suivant dans un fichier local `vision.toml` et appeler `AppConfig.from_toml(Path("vision.toml"))` après `from pathlib import Path`. La méthode lit explicitement le fichier via `tomllib`. Les champs absents gardent leurs défauts. Omettre les options valant `None`. La table `[tracker]` vient après les paramètres généraux.

```toml
video_path = "data/clips/13638303_1280_720_25fps.mp4"
vehicle_classes = [2, 3, 5, 7]
max_frames = 50
annotate = false

[tracker]
track_buffer = 20
```

### Vérifications physiques sur demande

- `config.validate_model()` vérifie un fichier de poids local existant, lisible et non vide.
- `config.validate_resources()` exige une vidéo, vérifie les poids puis le MP4 selon les mêmes critères. Pour une sortie, le dossier parent doit exister et être accessible en écriture. Refus des destinations existantes, des liens en destination et des chemins sortant de `results/` après résolution des liens.
- En cas de succès, ces méthodes renvoient `None`. Selon le problème, elles lèvent `ValueError`, `FileNotFoundError`, `FileExistsError` ou `PermissionError`. Elles ne créent aucun dossier ni fichier. Le détecteur contrôle le contenu des poids. Le pipeline vérifie le décodage et l’encodage à l’exécution. Les vérifications physiques de la vidéo sont indépendantes de celles du détecteur, ce qui permet d’injecter un détecteur simulé sans poids.

## 4. Résultats image par image et bilan

| Structure | Champs du constructeur dans l’ordre | Propriétés calculées |
| --- | --- | --- |
| `VideoMetadata` | `width: int`, `height: int`, `fps: float`, `frame_count: int` ou `None` par défaut | `duration_seconds` vaut `frame_count / fps` ou `None` si le nombre d’images est inconnu. |
| `FrameResult` | `frame_index: int`, `timestamp_seconds: float`, `detections: tuple[Detection, ...] = ()`, `tracked_vehicles: tuple[TrackedVehicle, ...] = ()` | Aucune image conservée. |
| `VideoSummary` | `metadata: VideoMetadata`, `processed_frames: int`, `elapsed_seconds: float`, `output_path: Path` ou `None` par défaut, `iou_applied: bool` ou `None` par défaut | `duration_seconds = processed_frames / metadata.fps`. `processing_fps = processed_frames / elapsed_seconds`, ou `None` si le temps mesuré est nul. |

- **Source.** Les dimensions en pixels et le nombre d’images connu sont des entiers strictement positifs. La cadence source est finie et strictement positive. Le nombre annoncé peut être une estimation.
- **Image.** Le constructeur vérifie les tuples, les types de leurs éléments, l’unicité des identifiants de suivi dans l’image et la concordance exacte des index et horodatages. Une image vide reste un résultat valide. Une détection non confirmée peut figurer dans `detections` avec `tracked_vehicles=()`. En mode suivi, le tracker avance même sans détection et ne publie que les pistes confirmées associées à une observation courante.
- **Bilan.** Le nombre traité est strictement positif. Le temps de traitement est fini et positif ou nul. Il exclut le chargement du modèle et la notification finale, et inclut les rappels synchrones exécutés en cours de traitement. La durée vidéo traitée peut différer de la durée source si `max_frames` est fixé. `iou_applied` indique si la NMS a utilisé le seuil IoU, ou reste inconnu. Une sortie sera signalée uniquement après fermeture réussie du fichier.
- **Erreur.** `PipelineError(stage, message, frame_index=None)` est une exception Python. La lever interrompt le flux, évite de confondre une image vide avec un échec et permet de conserver la cause avec `raise ... from ...`. Le message doit être une chaîne non vide, l’index un entier positif ou nul si connu. Les étapes admises sont `config`, `model`, `read`, `detect`, `track`, `annotate`, `write` et `callback`. L’appelant fournira un message sans secrets ni trace interne.

Chaque résultat métier et chaque erreur expose `to_dict()`. Les propriétés calculées sont incluses et le chemin de sortie devient une chaîne. Les tuples de coordonnées deviennent des tableaux lors de l’encodage JSON. Une image NumPy BGR n’est pas directement sérialisable en JSON. La transmettre uniquement via `on_preview` évite de conserver les images dans les résultats.

```python
import json
from monprojet.contracts import PipelineError, VideoMetadata, VideoSummary

metadata = VideoMetadata(1280, 720, 25.0)
summary = VideoSummary(metadata, processed_frames=75, elapsed_seconds=12.0, iou_applied=False)
assert metadata.duration_seconds is None
assert summary.duration_seconds == 3.0
assert summary.processing_fps == 6.25
payload = json.dumps(summary.to_dict(), allow_nan=False)
error = PipelineError("read", "Image illisible", frame_index=51)
assert error.to_dict()["stage"] == "read"
```

## 5. Interfaces des modules de vision

La détection sur image, la lecture vidéo et le suivi facultatif sont opérationnels. Les types définis plus haut sont supposés importés.

### Détection dans `detector.py`

```python
import numpy as np
from numpy.typing import NDArray

type Frame = NDArray[np.uint8]

class VehicleDetector:
    def __init__(self, config: AppConfig) -> None: ...
    @property
    def end_to_end(self) -> bool | None: ...
    def load(self) -> None: ...
    def detect(self, frame: Frame) -> tuple[Detection, ...]: ...

def annotate(frame: Frame, detections: tuple[Detection, ...]) -> Frame: ...
def annotate_tracks(
    frame: Frame, vehicles: tuple[TrackedVehicle, ...], *, show_point: bool = True,
) -> Frame: ...
```

Une image OpenCV est un tableau BGR `uint8` non vide de dimensions `(H, W, 3)`. Le détecteur charge les poids locaux une fois par instance, explicitement avec `load()` ou lors du premier appel valide à `detect()`. La conversion privée contrôle classes, scores et boîtes. Aucun tenseur ni objet `Results` dans le contrat public. Une image sans véhicule produit `()`. Une erreur lève `PipelineError` à l’étape `model`, `detect` ou `annotate`.

`annotate` retourne une copie avec boîtes, classes et scores, sans charger YOLO. Le pipeline la réutilise pour les aperçus et les sorties vidéo. Le modèle local fonctionne en mode de bout en bout sans NMS classique. Pour cette configuration, le bilan renseigne `iou_applied=False`. Voir les [essais sur le bus](vision/detection.md).

### Suivi dans `tracker.py`

```python
class VehicleTracker:
    def __init__(self, config: TrackerConfig, fps: float, *, width: int, height: int) -> None: ...
    def update(
        self, detections: tuple[Detection, ...], frame_index: int, timestamp_seconds: float,
    ) -> tuple[TrackedVehicle, ...]: ...
    def reset(self) -> None: ...
```

Le tracker réutilise les détections de l’image et appelle `BYTETracker.update` une fois par image, y compris pour `()`. L’index commence à zéro, avance de un et correspond au temps `frame_index / fps`. Une piste perdue, non confirmée ou seulement prédite est exclue du résultat public. La classe et le score sont ceux de l’observation associée. La catégorie peut changer pour un même ID. Une incohérence lève `PipelineError` à l’étape `track`. Après une erreur interne d’association, appeler `reset()` avant toute réutilisation. Chaque appel vidéo crée une nouvelle session. Voir le [cycle de vie des pistes](vision/tracking.md).

### Lecture, annotation et orchestration dans `pipeline.py`

```python
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from monprojet.pipeline import Detector, VideoProgress

def open_video(
    video_path: Path,
) -> AbstractContextManager[tuple[VideoMetadata, Iterator[Frame]]]: ...

def process_video(
    config: AppConfig, *,
    detector: Detector | None = None,
    tracking: bool = False,
    on_start: Callable[[VideoMetadata], None] | None = None,
    on_frame: Callable[[FrameResult], bool | None] | None = None,
    on_preview: Callable[[int, Frame], None] | None = None,
    on_progress: Callable[[VideoProgress], None] | None = None,
) -> VideoSummary: ...
```

1. `open_video` s’utilise dans un bloc `with`. Il vérifie les dimensions, la cadence et la première image avant de fournir le flux. La première image est restituée sans double décodage. La sortie du bloc libère le lecteur, y compris après une interruption.
2. `process_video` appelle `on_start` une fois. Le détecteur fourni doit exposer `load()` et `detect(frame)`. Par défaut, le pipeline construit un seul `VehicleDetector(config)`. Avec `tracking=False`, chaque `FrameResult` contient les détections et `tracked_vehicles=()`. Avec `tracking=True`, un `VehicleTracker` reçoit la cadence et les dimensions de la source, puis les détections de chaque image. Le résultat conserve les détections initiales et les pistes associées.
3. Si une sortie ou un aperçu est demandé, le pipeline utilise `annotate` en détection seule, `annotate_tracks` en suivi ou une copie brute si `config.annotate=False`. Les pistes affichent en plus l’ID et le centre inférieur. L’écriture précède `on_preview(index, image_bgr)`.
4. `on_frame(result)` reçoit chaque image traitée, même sans détection. Retourner explicitement `False` arrête le flux après cette image. Les rappels sont synchrones. Aucun historique d’images ou de résultats n’est accumulé.
5. `on_progress` reçoit un `VideoProgress` par image, puis un événement final après fermeture. Les champs sont `processed_frames`, `total_frames` (objectif estimé ou inconnu), `elapsed_seconds`, `load_seconds`, `detection_seconds`, `tracking_seconds` (temps cumulé des mises à jour, zéro en détection seule) et `stop_reason`. Les propriétés `frame_index` et `percentage` sont calculées. Le motif terminal vaut `end_of_stream`, `max_frames` ou `consumer`.
6. Une erreur lève `PipelineError` avec l’étape et l’index si disponible. L’encodeur et le lecteur sont libérés. Une sortie temporaire doit passer les contrôles de lecture avant publication sans écrasement. Voir le [guide du pipeline](vision/pipeline.md) pour les limites et les mesures.

## 6. Règles d’intégration et travail en parallèle

| Destinataire | Comment travailler avec ce contrat |
| --- | --- |
| Personne 2 | Fournir un rappel acceptant un `FrameResult` et exploiter `result.tracked_vehicles`, l’index et le temps. Comparer les positions par `track_id` dans une seule exécution. Réinitialiser l’état de comptage pour chaque vidéo. Les tests peuvent utiliser les exemples ci-dessous sans modèle. |
| Personne 3 | Conserver les métadonnées reçues à l’ouverture. À chaque rappel, afficher `frame_index + 1` images traitées. Si `frame_count` ou `max_frames` est connu, calculer le rapport à la plus petite de ces valeurs disponibles et plafonner à 99 % avant succès. Sinon, afficher le nombre seul. Utiliser `on_progress` pour le pourcentage. Le dernier événement indique 100 % à la fin du flux ou à la limite, et `None` après un arrêt demandé par le consommateur. Intercepter `PipelineError` avec son étape et son index éventuel. |
| Personnes 2 et 3 | Quand les deux consommateurs sont présents, l’appelant fournit un unique `on_frame` qui leur transmet le même résultat. Un aperçu peut être ignoré sans perdre de données de suivi. Une ligne tracée sur un aperçu redimensionné doit être reconvertie dans le repère source, marges exclues. |
| Personne 4 | Utiliser les paramètres effectifs et les champs du bilan depuis le code d’intégration. Les tests du contrat peuvent fonctionner sur des exemples en mémoire. Aucun import de DVC ou MLflow dans les modules de vision. |

Les consommateurs lisent les résultats sans les modifier. Traiter les images au fil de l’eau, sans conserver la vidéo en mémoire ni créer systématiquement une vidéo annotée. Aucun export automatique de trajectoires ou d’images. Toute modification de champ, d’unité, d’origine ou de convention temporelle demande une mise à jour concertée des exemples et des futurs tests.

## 7. Exemples simulés

Exemples fictifs du mode `tracking=True`. Extraits d’une vidéo de 1 280 × 720 px à 25 images/s. Les tableaux JSON correspondent aux tuples Python. Le premier exemple montre une boîte légèrement ajustée par le suivi. L’image suivante est vide. Ces données ne proviennent d’aucun clip du dépôt.

```json
[
  {
    "frame_index": 50,
    "timestamp_seconds": 2.0,
    "detections": [
      {"class_id": 2, "class_name": "car", "confidence": 0.91,
       "bbox": [300.0, 210.0, 460.0, 350.0]}
    ],
    "tracked_vehicles": [
      {"track_id": 17, "class_id": 2, "class_name": "car", "confidence": 0.91,
       "bbox": [302.0, 210.0, 460.0, 349.0], "reference_point": [381.0, 349.0],
       "frame_index": 50, "timestamp_seconds": 2.0}
    ]
  },
  {
    "frame_index": 51,
    "timestamp_seconds": 2.04,
    "detections": [],
    "tracked_vehicles": []
  }
]
```

Exemple indépendant de bilan fictif, sans écriture vidéo, avec un total initial inconnu.

```json
{
  "metadata": {"width": 1280, "height": 720, "fps": 25.0, "frame_count": null, "duration_seconds": null},
  "processed_frames": 75,
  "duration_seconds": 3.0,
  "elapsed_seconds": 12.0,
  "processing_fps": 6.25,
  "output_path": null,
  "iou_applied": false
}
```

## 8. Points de coordination pour les intégrations futures

| Membres concernés | Proposition de départ |
| --- | --- |
| Groupe · Types partagés et compatibilité | Confirmer la responsabilité de la personne 1 sur `contracts.py`, les noms des champs, les tuples immuables et les quatre classes COCO. |
| Personnes 1 et 2 · Géométrie et pistes | Retenir le centre inférieur, les coordonnées source continues, les pistes confirmées avec observation courante et la règle de réinitialisation. Définir côté comptage la gestion des pertes d’ID et des changements de classe. |
| Personnes 1 et 2 · Temps et réglages | Limiter la V1 à la cadence constante et à l’indexation depuis zéro. Valider ByteTrack, ses seuils, la taille d’entrée et le traitement de l’IoU avant de figer les réglages d’évaluation. |
| Personnes 1 et 3 · Interface | Valider les rappels synchrones, le format BGR, la progression si le total est inconnu, les erreurs et la lecture du codec `mp4v` dans l’interface. |
| Personnes 1 et 4 · Exécution | Confirmer CPU par défaut, politique GPU, chemins locaux, profil du tracker et champs du bilan utiles à la reproductibilité. |
| Groupe · Sorties et coordination | Désigner le responsable de `export.py` et de l’assemblage des rappels. Fixer la conservation des sorties et les conditions de partage des vidéos annotées. |

## 9. Vérifier les contrats

Les tests utilisent des données synthétiques sans inférence, sans modèle et sans décodage des clips. Depuis la racine du projet sous Windows, exécuter la commande suivante.

```powershell
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_config.py tests/test_contracts.py -v -p no:cacheprovider
```

Les [tests du détecteur](../tests/test_detector.py) ajoutent des cas synthétiques et trois tests d’intégration avec les poids locaux. Les [commandes de sélection](vision/detection.md#tests) séparent les deux groupes. Les [tests du pipeline](../tests/test_pipeline.py) couvrent également les flux synthétiques, les rappels, la protection des sorties et quatre extraits réels limités à cinq images. Les [tests de suivi](../tests/test_tracker.py) distinguent moteur simulé et réel. Les quatre essais `TestVideoTracking` traitent chacun les 30 premières images avec YOLO et ByteTrack.
