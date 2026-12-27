# Comptage et évaluation

**Personne 2 · Comptage et évaluation** · **Branche** `feature/counting-evaluation` · **Base** `feature/ai-vision` (`97de443`)

Ce document décrit comment les pistes de la personne 1 deviennent des passages comptés, comment ces passages sont comparés à une vérité terrain et selon quels critères le système est accepté. Il complète la section 5 de l'[étude de conception](etude-de-conception.md) et le [contrat d'interfaces](contrats-interfaces.md).

| Module | Rôle | Tests |
| --- | --- | --- |
| [`monprojet/counter.py`](../monprojet/counter.py) | Ligne virtuelle, franchissements orientés, anti-doublons, totaux | [`tests/test_counter.py`](../tests/test_counter.py) · 40 |
| [`monprojet/baseline.py`](../monprojet/baseline.py) | Référence automatique OpenCV sans YOLO | [`tests/test_baseline.py`](../tests/test_baseline.py) · 14 |
| [`monprojet/evaluation.py`](../monprojet/evaluation.py) | Vérité terrain, appariement, métriques, critères | [`tests/test_evaluation.py`](../tests/test_evaluation.py) · 28 |
| [`data/annotations/`](../data/annotations/README.md) | Vérité terrain par vidéo et protocole | validée par `test_evaluation.py` |
| [`scripts/annotate_crossings.py`](../scripts/annotate_crossings.py), [`evaluate_counting.py`](../scripts/evaluate_counting.py), [`demo_counting.py`](../scripts/demo_counting.py) | Saisie, évaluation complète, démonstration | — |

## 1. Algorithme de comptage

```mermaid
flowchart LR
    P["P1 · FrameResult<br/>tracked_vehicles"] --> R["Point de référence<br/>centre bas de la boîte"]
    R --> S{"Côté de la ligne<br/>hors bande morte ?"}
    S -- non --> W["Attendre"]
    S -- "oui, côté changé" --> I{"Trajet coupe<br/>le segment ?"}
    I -- non --> W
    I -- oui --> D{"Piste déjà<br/>comptée ?"}
    D -- oui --> X["Ignoré<br/>ignored_crossings"]
    D -- non --> E["CrossingEvent<br/>sens + catégorie"]
    E --> T["CountSummary<br/>totaux catégorie × sens"]
```

1. **Point de référence.** `TrackedVehicle.reference_point = ((x1 + x2) / 2, y2)`, fixé avec P1. Sur une caméra en plongée, ce point approche le contact avec la route ; une ligne tracée au sol le compare au bon endroit.
2. **Côté.** `signed_distance = ((B − A) × (P − A)) / |B − A|` pour une ligne `A → B`. Dans le repère image (y vers le bas), pour une ligne tracée de gauche à droite, le côté positif est sous la ligne. `directions[0]` (par défaut `in`) est le passage du négatif vers le positif.
3. **Bande morte (`hysteresis_px`, défaut 4 px).** Un point à moins de cette distance ne change pas le côté mémorisé. Le tremblement d'une boîte posée sur la ligne ne produit donc aucun événement.
4. **Segment et pas droite infinie.** Le changement de côté n'est retenu que si le trajet entre les deux positions confirmées coupe le segment `A-B`. Un véhicule qui passe à côté de la ligne tracée n'est pas compté.
5. **Anti-doublons.** `repeat_policy="once_per_track"` (défaut) : une piste ne produit qu'un événement, même si elle oscille ou fait demi-tour. `once_per_direction` autorise un aller et un retour ; il se choisit avec `--repeat-policy once_per_direction` dans `demo_counting` et `evaluate_counting`. Les franchissements refusés sont comptés dans `ignored_crossings` pour le diagnostic.
6. **Pertes de piste (`max_gap_frames`, défaut 30 = `track_buffer` de ByteTrack).** Après une absence plus longue, l'ancienne position est oubliée : on n'invente pas de trajet à travers une occultation. La mémoire « déjà compté » est, elle, conservée pendant toute la vidéo.
7. **Catégorie.** La classe peut changer pour un même identifiant (contrat P1). Le compteur publie le vote majoritaire pondéré par la confiance sur l'historique de la piste jusqu'au franchissement.
8. **Filtres facultatifs.** `allowed_classes`, `allowed_directions`, `min_observations` (défaut 2).

### Limites connues

- Un **changement d'identifiant** au moment du passage (occultation) peut faire perdre le passage ou, si l'ancienne et la nouvelle piste franchissent toutes deux, le compter deux fois.
- Une boîte **coupée par le bord de l'image** déplace le point de référence : placer la ligne loin des bords.
- Un véhicule qui **apparaît déjà de l'autre côté** de la ligne (détection tardive) n'est pas compté.

## 2. Contrat P2 → P1 / P3

```python
from monprojet.counter import CounterConfig, CountingLine, LineCounter
from monprojet.pipeline import process_video

line = CountingLine((0, 500), (1280, 500), name="ligne_principale", directions=("in", "out"))
counter = LineCounter(CounterConfig(line=line))
process_video(config, tracking=True, on_frame=counter)   # counter(result) renvoie None
summary = counter.summary()
summary.total                    # 42
summary.by_direction             # {"in": 25, "out": 17}
summary.by_class                 # {"car": 36, "motorcycle": 2, "bus": 1, "truck": 3}
summary.by_class_and_direction   # {"car": {"in": 21, "out": 15}, …}
summary.to_rows()                # [{"line_name", "class_name", "direction", "count"}, …] → export CSV (P3)
summary.to_dict()                # JSON, événements compris
```

Les valeurs ci-dessus sont fictives. Si P3 a aussi besoin de `on_frame`, l'appelant passe une fonction qui appelle le compteur puis l'interface avec le même `FrameResult`. Appeler `counter.reset()` (ou créer un nouveau compteur) pour chaque vidéo.

| Champ de `CrossingEvent` | Type | Signification |
| --- | --- | --- |
| `frame_index`, `timestamp_seconds` | `int`, `float` | Première image confirmée de l'autre côté de la ligne |
| `track_id` | `int` | Identifiant ByteTrack (ou baseline) |
| `class_name`, `class_id` | `str`, `int \| None` | Catégorie votée ; `unknown` / `None` pour la baseline |
| `direction` | `str` | Un des deux libellés de la ligne |
| `position` | `(float, float)` | Point d'intersection avec la ligne, pixels source |
| `line_name` | `str` | Nom de la ligne |

## 3. Baseline OpenCV

L'étude de conception demande une référence automatique simple à battre (critère 6). [`MotionBaseline`](../monprojet/baseline.py) :

1. soustraction de fond MOG2 (`history=500`, `varThreshold=16`), ombres retirées par seuillage à 200 ;
2. ouverture, fermeture et deux dilatations avec un noyau elliptique 5 × 5 ;
3. contours externes d'aire ≥ 400 px² ;
4. suivi par plus proche centroïde (≤ 80 px, 10 images manquées au plus) ;
5. **même** `LineCounter`, même ligne, même point de référence (centre bas du blob).

Elle ne distingue pas les classes (`unknown`) et fusionne souvent des véhicules proches ; c'est attendu d'une baseline. Ses réglages sont initiaux et ne doivent pas être optimisés sur `test`.

## 4. Vérité terrain

Le format, la séparation `dev`/`test` et le protocole d'annotation sont décrits dans [`data/annotations/README.md`](../data/annotations/README.md). Résumé : un JSON par vidéo, passages notés à l'image près avec catégorie et sens, statut `draft` puis `validated` après relecture croisée.

## 5. Métriques

| Métrique | Définition | Fonction |
| --- | --- | --- |
| Erreur absolue | `|compté − réel|` (total, par sens, par catégorie) | `CountError.absolute_error` |
| Erreur signée | `compté − réel` (positif = surcomptage) | `CountError.signed_error` |
| Erreur relative | `100 × |compté − réel| / réel`, **non définie si réel = 0** | `CountError.relative_error` |
| Appariement | Un prédit ↔ un réel, même sens, `|Δ image| ≤ tolérance` (défaut 15 images), par écart croissant | `match_events` |
| Précision / rappel / F1 | `VP / (VP + FP)`, `VP / (VP + FN)` sur les événements appariés | `VideoEvaluation` |
| Doublons | FP issus d'une piste déjà appariée ou tombant sur un passage réel déjà pris | `MatchResult.duplicates` |
| Fausses détections | Autres FP | `MatchResult.spurious` |
| Passages manqués | FN | `MatchResult.missed` |
| Exactitude de catégorie | Part des VP dont la catégorie est correcte | `VideoEvaluation.class_accuracy` |

La tolérance de 15 images vaut 0,6 s à 25 images/s et 0,25 s à 59,94 images/s. Elle absorbe l'écart entre l'image choisie par l'annotateur et la première image confirmée par le compteur.

### Critères d'acceptation (étude de conception)

| # | Critère | Calcul |
| --- | --- | --- |
| 1 | Erreur relative moyenne ≤ 10 % | Moyenne des erreurs relatives **totales** par vidéo, vidéos avec ≥ 1 passage réel |
| 2 | Erreur relative ≤ 20 % pour chaque vidéo | Vidéos en échec listées dans `failing_videos` |
| 4 | Pas de double comptage d'un même franchissement | `duplicates` mesuré et rapporté |
| 6 | Meilleur que la baseline | `compare_systems(...)["beats_baseline"]` sur les mêmes vidéos |

## 6. Lancer l'évaluation

```powershell
# Réglages sur dev (annotations brouillons autorisées)
python -B -m scripts.evaluate_counting --split dev --include-draft
# Évaluation finale, uniquement sur les annotations test validées, après avoir figé les réglages
python -B -m scripts.evaluate_counting --split test --mlflow
```

Chaque exécution crée `results/evaluation/<split>-<horodatage>/` (non versionné) avec `run.json` (commit Git, versions, arguments), les événements de chaque système et vidéo, `summary.json` et `report.md`. Recopier le `report.md` final dans la section 7 avec l'identifiant du run.

## 7. Résultats

> **Pas encore de résultats réels.** Au 15 décembre 2026, les vidéos et les poids YOLO sont disponibles sur le poste de la personne 2 (restaurés et vérifiés, voir la [traçabilité](comptage/tracabilite.md)), mais aucune vérité terrain n'est encore saisie ni validée. Aucun chiffre de précision du comptage ne peut donc être annoncé. Les 82 tests automatiques valident les règles de comptage et le calcul des métriques sur des données simulées, pas la performance sur vidéo réelle.

| Étape restante | Responsable | Prérequis |
| --- | --- | --- |
| ~~Récupérer clips et poids~~ (fait le 15/12/2026) | P2 | — |
| Placer les lignes et annoter les 4 vidéos, relecture croisée | P2 + un relecteur | Clips |
| Régler hystérésis, tolérance, ligne sur `dev` | P2 | Annotations `dev` |
| Évaluation `test` YOLO et baseline, report des chiffres ici | P2 | Annotations `test` validées, réglages figés |
| Comparaison des runs dans MLflow | P2 + P4 | `--mlflow` |
