# Brancher les trois consommateurs de la vision

[Guide principal](README.md) · [Contrats complets](../contrats-interfaces.md) · [Exemple exécutable](../../scripts/demo_vision_integration.py)

Les exemples s’exécutent depuis la racine avec l’environnement du projet. Lancer le premier bloc avant les exemples Python des personnes 2 et 3. Les deux appels à `process_video` illustrent des usages séparés. Pour une application commune, réunir les rappels dans un seul appel.

```python
import os
from dataclasses import replace
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

from monprojet.config import AppConfig
from monprojet.contracts import FrameResult, PipelineError, VideoMetadata, VideoSummary
from monprojet.pipeline import VideoProgress, process_video

profile = AppConfig.from_toml(Path("configs/vision_cpu.toml"))
config = replace(profile, video_path=Path("data/clips/19310840-hd_1280_720_25fps.mp4"),
                 max_frames=12)
```

## Personne 2 · comptage et évaluation

```python
def receive(result: FrameResult) -> None:
    if result.frame_index < 2:
        for vehicle in result.tracked_vehicles[:2]:
            print(vehicle.to_dict())

summary = process_video(config, tracking=True, on_frame=receive)
print(summary.processed_frames)
```

`result.detections` conserve les observations du détecteur après son filtrage. `result.tracked_vehicles` contient les `TrackedVehicle` publiés. Le premier tuple peut être non vide quand le second est vide. La correspondance ne se fait jamais par position dans les tuples.

| Champ | Type et sens |
|---|---|
| `track_id` | Entier positif local à la session, unique dans une image. Une perte prolongée peut conduire à une nouvelle identité. |
| `class_id` | Entier COCO parmi 2, 3, 5 et 7. |
| `class_name` | Nom correspondant, respectivement `car`, `motorcycle`, `bus` et `truck`. La catégorie peut changer pour le même ID. |
| `confidence` | Score brut de l’observation associée dans [0, 1]. Il ne mesure ni la fiabilité de l’ID ni le résultat d’un vote. |
| `bbox` | Tuple de quatre coordonnées flottantes `(x1, y1, x2, y2)` dans l’image source. Boîte ajustée par le suivi, bornée à la largeur et à la hauteur. |
| `reference_point` | Propriété calculée `((x1 + x2) / 2, y2)`, également présente dans `to_dict()`. |
| `frame_index` | Entier commençant à zéro dans la session. |
| `timestamp_seconds` | Temps source en secondes, égal à `frame_index / fps` pour une cadence constante. |

L’origine est en haut à gauche, x augmente vers la droite et y vers le bas. Les limites droites et basses peuvent atteindre la largeur et la hauteur. Pour indexer directement un pixel, borner aux indices valides. Exemple fictif, la boîte `(100, 50, 160, 120)` donne `(130, 120)`. Ce centre inférieur approche le contact avec la chaussée. Il peut être décalé si le véhicule est tronqué.

Réinitialiser l’état du consommateur à chaque vidéo. Une prédiction seule d’une piste perdue reste interne. Une piste peut disparaître, revenir sous le même ID ou être fragmentée. Deux pistes peuvent aussi couvrir le même véhicule. **Le nombre d’ID distincts ne donne pas le nombre de passages.**

## Personne 3 · aperçu, progression et arrêt

```python
import cv2
from monprojet.detector import Frame

def start(meta: VideoMetadata) -> None:
    print(meta.width, meta.height, meta.fps, meta.frame_count)

def preview(index: int, bgr: Frame) -> None:
    if index == 0:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        print("Aperçu RGB", rgb.shape, rgb.dtype)

def frame(result: FrameResult) -> bool:
    receive(result)
    return result.frame_index < 4

def progress(event: VideoProgress) -> None:
    if event.stop_reason:
        print(event.processed_frames, event.percentage, event.stop_reason)
        print(event.load_seconds, event.detection_seconds, event.tracking_seconds)

try:
    report: VideoSummary = process_video(
        config, tracking=True, on_start=start, on_frame=frame,
        on_preview=preview, on_progress=progress,
    )
    print(report.duration_seconds, report.elapsed_seconds, report.processing_fps)
except PipelineError as error:
    print(error.stage, error.frame_index, error.message)
    raise
```

- `on_start` reçoit les métadonnées après ouverture. Le nombre total d’images peut être inconnu.
- `on_preview` reçoit un tableau NumPy `uint8` de forme hauteur × largeur × 3, BGR, annoté si `annotate=True`. Convertir en RGB seulement si l’affichage le demande. Pour une vue redimensionnée, tenir compte de l’échelle et des marges avant toute conversion vers la source.
- `on_frame` reçoit les objets structurés après l’aperçu. Renvoyer exactement `False` arrête après l’image courante, déjà écrite si une sortie est demandée. L’exemple s’arrête à l’index 4, soit cinq images. `True` et `None` laissent continuer.
- `on_progress` se déclenche après chaque image et une dernière fois à la clôture. Le dernier événement reprend l’index précédent. Le pourcentage peut manquer et reste plafonné à 99 avant la fin. `end_of_stream` et `max_frames` donnent 100 %, `consumer` donne `None`.
- `VideoSummary` regroupe métadonnées, nombre traité, durée source traitée, temps de boucle hors chargement du modèle, débit, chemin de sortie éventuel et information sur l’IoU. Les rappels sont synchrones. Leur durée affecte le débit. Conserver au plus le dernier aperçu si aucun historique n’est nécessaire.

## Personne 4 · traçabilité

Conserver la révision du code, le TOML, les versions Python et bibliothèques, le système, le CPU, les threads mesurés, le périphérique, les empreintes du modèle et du fichier source. La [fiche de validation](evidence/validation.json) regroupe ces éléments pour les essais locaux. Pour chaque passage, relever aussi la taille demandée et la forme réelle, les classes, les seuils, le buffer, la fusion, les FPS de la source, ses dimensions, le début, la limite, la chauffe et l’état des annotations.

| Fichier local | Exploitation |
|---|---|
| `environment.json` | Environnement du lot. Les anciens lots ne consignent pas tous les mêmes champs. |
| `trial-NNN.json` | Un passage, ses paramètres, temps, observations, état final et relevés mémoire. |
| `summary.csv` | Une ligne par essai. Colonnes complexes encodées en JSON. Les valeurs importées par PowerShell sont du texte. |
| `trial-NNN.jsonl` | Trace facultative sous `--trace`. Une ligne par image avec détections, pistes et candidats. Permet la relecture hors inférence. |

Après le [petit benchmark](README.md#mesurer-et-comparer), utiliser le dossier affiché dans `$lot`.

```powershell
Import-Csv "$lot/summary.csv" | Select-Object trial, image_size, frames, processing_fps, tracking_s
$trial = Get-Content -Raw -Encoding UTF8 "$lot/trial-001.json" | ConvertFrom-Json
$trial | Select-Object video, fps, image_size, threads, stop, elapsed_s, inference_s, tracking_s
$trial.samples | Select-Object frame, rss_mib, active, lost, removed
```

Le débit global se calcule en divisant la somme des images par la somme des temps de boucle. `inference_s` est déjà compris dans `detection_s`. Ne pas additionner ces deux colonnes. Les données brutes peuvent contenir le chemin absolu local. Pour partager, utiliser les [preuves expurgées](evidence/manifest.md). Aucun appel DVC ou MLflow n’est requis par la vision.
