# Détection de véhicules sur une image avec YOLO26n

La [comparaison CPU](optimization.md) mesure les tenseurs effectivement transmis à YOLO pour les tailles 320, 480 et 640 ainsi que les latences d’inférence et le nombre de petites boîtes.

Le [détecteur](../../monprojet/detector.py) répond à une question simple. Quels véhicules le modèle reconnaît-il dans cette image, et où sont-ils ? Il renvoie une observation par boîte retenue. Il ne sait pas encore si un véhicule a déjà été vu sur une autre image ni s’il franchit une ligne.

## Utilisation en Python

Depuis la racine du projet, avec l’environnement existant et les poids historiques disponibles localement.

```python
import cv2
from monprojet.config import AppConfig, PROJECT_ROOT
from monprojet.detector import VehicleDetector, annotate

frame = cv2.imread(str(PROJECT_ROOT / "yolo/bus.jpg"))
detector = VehicleDetector(AppConfig())
detector.load()
detections = detector.detect(frame)
for item in detections:
    print(item.class_name, f"{item.confidence:.2%}", item.bbox)
preview = annotate(frame, detections)
```

Le modèle pré-entraîné analyse l’image redimensionnée par Ultralytics et prédit des boîtes avec des scores de classe. La bibliothèque remet les coordonnées dans le repère de l’image d’origine. Le détecteur filtre ces prédictions puis les convertit en objets Python. Les poids restent inchangés.

## Interface et cycle de vie

| Signature | Comportement |
| --- | --- |
| `VehicleDetector(config: AppConfig)` | Conserve la configuration. Aucune lecture des poids au constructeur ou à l’import du module. |
| `load() -> None` | Vérifie le fichier et son empreinte, le périphérique, la tâche `detect` et les quatre correspondances COCO. Conserve le modèle après succès. Les appels suivants réutilisent cette instance. |
| `end_to_end: bool \| None` | Propriété en lecture seule. Vaut `None` avant le chargement, puis indique le mode du modèle. |
| `detect(frame: Frame) -> tuple[Detection, ...]` | Valide l’image avant le chargement éventuel, lance une prédiction sur une copie et renvoie un tuple, éventuellement vide. |
| `_convert_results(result: Results) -> tuple[Detection, ...]` | Méthode privée. Transfère les boîtes sur CPU, convertit les valeurs en scalaires Python et contrôle les données. |
| `annotate(frame: Frame, detections: tuple[Detection, ...]) -> Frame` | Fonction autonome. Dessine sur une copie les boîtes et les libellés colorés par classe, avec le score en pourcentage. Accepte aussi des observations synthétiques. |

Le type `Frame` correspond à un tableau NumPy `uint8` non vide de forme `(hauteur, largeur, 3)`. Les canaux doivent être en ordre BGR. Un tableau RGB peut avoir exactement la même forme, il appartient donc à l’appelant de respecter cet ordre.

Le seul fichier accepté est `yolo/yolo26n.pt`. L’empreinte SHA-256 de référence vient du [README](../../README.md#modèle-yolo26n). Un chemin absent ou des poids différents provoquent un arrêt avant la construction de YOLO. Un appel à `detect` n’écrit aucune prédiction dans `runs/`.

## Réglages et catégories

| Champ de [AppConfig](../../monprojet/config.py) | Défaut | Utilisation |
| --- | --- | --- |
| `confidence_threshold` | 0,25 | `conf`, score strictement supérieur au seuil. |
| `iou_threshold` | 0,45 | `iou`, transmis au moteur, inactif pour la suppression des doublons dans le mode observé. |
| `image_size` | 640 | `imgsz`, taille cible en pixels pour l’inférence. |
| `device` | `cpu` | Chargement et prédiction sur CPU. `cuda:0` exige un GPU disponible et une installation compatible. |
| `vehicle_classes` | `(2, 3, 5, 7)` | `classes`, filtre COCO de voitures, motos, bus et camions. |
| `max_detections` | 300 | `max_det`, limite du nombre de prédictions. |

Les identifiants et noms COCO sont conservés tels quels. Les classes autorisées sont `2 car`, `3 motorcycle`, `5 bus` et `7 truck`. Le filtre est appliqué dans `predict` puis vérifié lors de la conversion. Pour étudier uniquement les bus, utiliser `VehicleDetector(AppConfig(vehicle_classes=(5,)))`. Pour modifier des paramètres pendant une étude, créer une nouvelle instance avec sa propre configuration.

## Coordonnées et résultats

Le [contrat Detection](../contrats-interfaces.md#2-observations-et-repère-commun) conserve `class_id: int`, `class_name: str`, `confidence: float` et `bbox: tuple[float, float, float, float]`. L’origine est en haut à gauche. Les x augmentent vers la droite et les y vers le bas. L’ordre est `(x1, y1, x2, y2)` en pixels continus, sans normalisation.

- Une boîte partiellement visible est ramenée à son intersection avec l’image. Les bornes sont `0 ≤ x1 < x2 ≤ largeur` et `0 ≤ y1 < y2 ≤ hauteur`.
- Une boîte non finie, inversée, vide ou entièrement hors champ est écartée. Les scores invalides, les classes exclues et les observations sous le seuil ou à égalité sont également écartés.
- Les coordonnées sont arrondies uniquement au dessin. Le dernier pixel est à `(largeur - 1, hauteur - 1)`.
- Un résultat valide sans observation retenue donne `()`. Les résultats métier se convertissent avec `item.to_dict()`. L’aperçu reste un tableau NumPy distinct.

## Gestion des erreurs

| Étape de `PipelineError` | Cas typiques |
| --- | --- |
| `model` | Fichier manquant, vide, différent des poids de référence, périphérique indisponible, tâche ou classes incompatibles. |
| `detect` | Image absente, vide ou mal formatée, échec de prédiction, nombre de résultats différent de un, dimensions ou noms incohérents, boîtes absentes ou structure invalide. |
| `annotate` | Image invalide, observation incompatible ou erreur de dessin OpenCV. |

Le champ `stage` distingue ces cas et `__cause__` conserve l’exception initiale pour le diagnostic. Le détecteur ne connaît pas l’index vidéo. Le futur pipeline pourra enrichir l’erreur avec cet index. Une erreur générale de structure interrompt le traitement de l’image, contrairement à une observation individuelle inutilisable.

## Mode end-to-end et NMS

Avec les poids locaux et Ultralytics 8.4.63, le modèle et son prédicteur indiquent tous deux `end2end=True`. La tête de détection sélectionne les prédictions les mieux notées. Dans le code installé, `ultralytics/models/yolo/detect/predict.py` appelle `non_max_suppression`, mais la branche de bout en bout dans `ultralytics/utils/nms.py` retourne les prédictions filtrées avant l’étape classique de comparaison des recouvrements. Aucune NMS supplémentaire n’est ajoutée. Le mode par défaut du modèle reste inchangé.

Essais directs sur `yolo/bus.jpg`, avec `conf=0.25`, sur CPU. Les contrôles sans filtre servent uniquement à observer le comportement interne de la bibliothèque.

| Réglage | Observation |
| --- | --- |
| Sans filtre de classes, `max_det=300` | Un bus et quatre personnes. |
| Classes 2, 3, 5 et 7, `iou=0` puis `iou=1` | Un bus dans les deux essais. Tenseurs de sortie identiques. |
| Classes 2, 3 et 7 | Aucune détection retenue. |
| Sans filtre de classes, `max_det=1` | Une seule boîte, celle du bus. |

La limite `max_det` intervient avant le filtrage des classes dans cette branche. Une limite très basse peut donc éliminer un véhicule si une autre catégorie est mieux notée. La valeur de 300 reste celle du projet. Le seuil IoU est transmis pour conserver une interface stable. Il n’a pas servi à une NMS classique dans le mode observé.

## Démonstration

Depuis la racine du dépôt, dans PowerShell, choisir une destination encore libre.

```powershell
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_detection --image yolo/bus.jpg --output results/bus_detection.jpg
```

Pour changer le seuil sans écrire d’image, utiliser par exemple la commande suivante.

```powershell
.\.venv-validation\Scripts\python.exe -B -m scripts.demo_detection --image yolo/bus.jpg --confidence 0.10
```

Le [script](../../scripts/demo_detection.py) utilise par défaut l’image du bus et le seuil de la configuration. Les chemins explicites sont relatifs au répertoire courant ou absolus. La sortie est facultative, au format JPEG ou PNG. Le script refuse de remplacer un fichier existant. Son mode hors ligne désactive aussi l’installation automatique des dépendances.

### Observation réelle avec les réglages par défaut

Exécution locale sous Windows, Python 3.12.6, Ultralytics 8.4.63, PyTorch 2.12.1+cpu, OpenCV 4.13.0.92 et NumPy 2.4.4. Image de 810 × 1 080 pixels.

| Mesure | Valeur observée |
| --- | --- |
| Résultat filtré | 1 bus, identifiant de classe 5 |
| Confiance | 92,3646 % |
| Boîte `xyxy` arrondie à deux décimales | `(0.00, 229.37, 806.10, 757.09)` |
| Chargement | 9,057 s |
| Premier appel à `detect` | 572,46 ms |
| Sortie locale ignorée par Git | `results/bus_detection.jpg` |

Le chargement inclut l’import différé des bibliothèques et le contrôle des poids. Le premier appel inclut la préparation du prédicteur, l’inférence et la conversion. Le dessin et l’écriture sont exclus des deux mesures. Ces temps correspondent à une seule exécution. Ils ne permettent pas d’estimer le débit d’une vidéo. Le score du bus est une confiance de détection individuelle, sans indication de précision globale.

## Tests

Tests unitaires avec observations simulées et tenseurs synthétiques, sans poids requis.

```powershell
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_detector.py -k "not TestIntegration" -v -p no:cacheprovider
```

Tests d’intégration sur CPU avec `yolo/yolo26n.pt` et `yolo/bus.jpg`.

```powershell
.\.venv-validation\Scripts\python.exe -B -m pytest tests/test_detector.py -k TestIntegration -v -p no:cacheprovider
```

Les trois tests d’intégration partagent un seul chargement. Ils contrôlent le modèle, les classes, les boîtes, le bus et le dessin. Ils sont signalés comme ignorés si une ressource manque. Aucun score précis n’est exigé.

## Limites et suite

La démonstration couvre une image et le CPU. Les trois autres catégories, les occultations et le changement d’échelle dans les scènes de circulation nécessitent des essais supplémentaires sur des données réelles. Le GPU n’a pas été testé.

Le [pipeline OpenCV](pipeline.md) réutilise un détecteur par traitement et transmet chaque tuple, y compris vide. À 0,25, les observations faibles entre 0,10 et 0,25 sont déjà filtrées. La [comparaison des seuils et de la fusion](optimization.md) détaille les effets sur les pistes. Le détecteur seul n’attribue aucun identifiant.
