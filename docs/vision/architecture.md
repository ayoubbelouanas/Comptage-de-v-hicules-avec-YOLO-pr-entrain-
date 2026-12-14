# Architecture de la contribution vision

[Guide principal](README.md) · [Contrats de données](../contrats-interfaces.md) · [Intégration](integration-guide.md)

## Composants et dépendances

Les flèches ci-dessous indiquent les appels et les dépendances. Le code applicatif peut utiliser la vision sans importer les outils d’expérimentation.

```mermaid
flowchart LR
    App["Appelant ou démonstration"] --> P["pipeline.py"]
    App --> C["config.py"]
    P --> C
    P --> K["contracts.py"]
    K --> C
    P --> D["detector.py"]
    P --> T["tracker.py"]
    P --> V["OpenCV"]
    D --> K
    D --> C
    D --> V
    D --> Y["Ultralytics YOLO et PyTorch"]
    T --> K
    T --> C
    T --> B["Ultralytics ByteTrack et lap"]
```

| Module | Responsabilité et invariants |
|---|---|
| [config.py](../../monprojet/config.py) | `AppConfig` et `TrackerConfig` immuables. Résout les chemins applicatifs depuis la racine, valide les paramètres à la construction et les ressources sur demande. |
| [contracts.py](../../monprojet/contracts.py) | Données immuables et sérialisables, vidéos, boîtes, classes, temps et unicité des ID dans une image. `PipelineError` porte l’étape, le message et l’index éventuel. |
| [detector.py](../../monprojet/detector.py) | Valide les poids historiques et les quatre noms COCO. Charge YOLO à la demande, prédit, convertit et borne les coordonnées. Le dessin travaille sur une copie. |
| [tracker.py](../../monprojet/tracker.py) | Transforme les détections en `Boxes`, vérifie la chronologie et la correspondance des pistes avec une observation courante. Une session possède son compteur d’ID. |
| [pipeline.py](../../monprojet/pipeline.py) | Lit séquentiellement, orchestre le suivi facultatif, crée les résultats, distribue les rappels et contrôle la sortie vidéo éventuelle. Expose aussi `VideoProgress`. |

Le [benchmark](../../scripts/benchmark_vision.py) utilise une boucle instrumentée séparée avec les mêmes composants, pour mesurer la forme du tenseur, le temps des étapes et la mémoire. L’[analyse](../../scripts/analyze_vision.py) peut relire les détections sans poids. Les scripts ne sont pas importés par les cinq modules.

## Flux des données

```mermaid
flowchart TD
    In["MP4 local"] --> F["Image BGR uint8"]
    F --> Y["VehicleDetector.detect"]
    Y --> O["Tuple de Detection"]
    O --> R["FrameResult"]
    O -->|Suivi actif| T["VehicleTracker.update"]
    T --> V["Tuple de TrackedVehicle"]
    V --> R
    R --> E["on_frame pour les personnes 2 et 3"]
    F --> A["Copie et dessin facultatifs"]
    R --> A
    A --> W["MP4 facultatif"]
    A --> U["on_preview pour la personne 3"]
    M["Métadonnées et temps"] --> S["on_start, on_progress et VideoSummary"]
    S --> L["Appelant et suivi des expériences"]
```

Sans suivi, `tracked_vehicles` vaut `()`. Une image sans détection reste une étape du suivi. Le tracker reçoit un tuple vide et fait avancer son état. Les boîtes de piste ajustées par Kalman peuvent différer des détections. Les deux tuples sont disponibles séparément et leur ordre ne permet pas de les apparier.

## Séquence d’une image

```mermaid
sequenceDiagram
    participant P as process_video
    participant O as OpenCV
    participant D as VehicleDetector
    participant Y as YOLO
    participant T as VehicleTracker
    participant A as Appelant
    P->>O: Obtenir la prochaine image
    O-->>P: Image BGR ou première image déjà lue
    P->>D: detect(frame)
    D->>Y: predict sur une copie
    Y-->>D: Results
    D-->>P: detections
    opt tracking actif
        P->>T: update(detections, index, temps)
        T-->>P: pistes publiées
    end
    P->>P: Construire FrameResult
    opt Sortie ou aperçu demandé
        P->>P: Annoter ou copier
        opt Sortie MP4
            P->>O: Écrire une image
        end
        opt Aperçu demandé
            P->>A: on_preview(index, image)
        end
    end
    opt Résultats demandés
        P->>A: on_frame(result)
        A-->>P: False pour arrêter après cette image
    end
    opt Progression demandée
        P->>A: on_progress(progress)
    end
```

**Un seul chargement par instance.** Avant la boucle, `process_video` appelle `load()`. Les appels suivants depuis `detect` constatent que le modèle est déjà chargé. Un appel sans détecteur injecté crée une instance. Pour plusieurs vidéos successives, on peut injecter le même détecteur si ses paramètres d’inférence restent identiques.

**Une seule prédiction par image de la boucle.** Le détecteur appelle `predict` une fois. Le tracker reçoit les boîtes déjà obtenues. Ni les rappels ni le dessin ne relancent YOLO dans les exemples fournis. La chauffe du benchmark appartient à une session séparée et précède la boucle mesurée.

## Cycle de vie d’une vidéo

```mermaid
stateDiagram-v2
    [*] --> Ouverture
    Ouverture --> Preparation : Première image validée
    Preparation --> Lecture : Ressources prêtes
    Lecture --> Traitement : Image disponible
    Traitement --> Lecture : Continuer
    Traitement --> Fermeture : max_frames ou consumer
    Lecture --> Fermeture : end_of_stream
    Fermeture --> Bilan : Sortie vérifiée si demandée
    Bilan --> [*] : Progression finale et résumé
    Ouverture --> Erreur : Entrée invalide
    Preparation --> Erreur : Initialisation impossible
    Lecture --> Erreur : Image invalide
    Traitement --> Erreur : Échec de traitement ou rappel
    Fermeture --> Erreur : Échec de sortie
    Bilan --> Erreur : Échec du rappel final
    Erreur --> [*] : PipelineError
```

1. `open_video` vérifie le MP4 et restitue la première image déjà décodée. `on_start` précède le chargement du détecteur.
2. La sortie éventuelle réserve un fichier temporaire exclusif sous `results/`. Chaque appel avec suivi construit un tracker neuf, même si les poids sont partagés. Deux sessions peuvent chacune publier l’ID 1.
3. Le temps vidéo est `index / fps`. La demande d’arrêt du consommateur prime sur la limite si elles surviennent simultanément.
4. Les blocs de contexte ferment lecteur et encodeur, y compris en cas d’exception. Après succès, la sortie temporaire est vérifiée puis publiée sans écrasement. Un échec du rappel terminal peut survenir après cette publication.
5. Une lecture infructueuse après le début peut correspondre à une fin de flux ou à une erreur de décodage. Le bilan doit être rapproché des métadonnées disponibles.

## Frontières du travail

La personne 2 reçoit les observations et décide des passages. La personne 3 gère l’affichage, l’interaction et l’arrêt. La personne 4 consigne les paramètres et les artefacts autorisés. La vision n’écrit ni compteur, ni interface, ni expérience MLflow. Les erreurs d’intégration se diagnostiquent avec les étapes `config`, `read`, `model`, `detect`, `track`, `annotate`, `write` et `callback`.
