# Vérité terrain des franchissements

**Responsable** · personne 2 (comptage et évaluation) · **Format lu par** [`monprojet/evaluation.py`](../../monprojet/evaluation.py)

Ce dossier contient un fichier JSON par vidéo de `data/clips/`. Il décrit la ligne de comptage et les passages réels, notés par un humain. Il sert de référence pour mesurer l'erreur du système YOLO et de la baseline OpenCV. Les vidéos ne sont pas versionnées dans Git (voir `data/clips.dvc`). Seules les annotations le sont.

## Séparation développement / test

| Vidéo | Cadence | Images | Split | Justification |
| --- | ---: | ---: | --- | --- |
| `12133151-hd_1280_720_60fps.mp4` | 59,94 | 1 849 | `dev` | Utilisée par P1 pour les réglages du suivi |
| `19310840-hd_1280_720_25fps.mp4` | 25 | 1 716 | `dev` | Utilisée par P1 pour les réglages et le test complet |
| `13638303_1280_720_25fps.mp4` | 25 | 2 043 | `test` | Réservée à l'évaluation finale |
| `3779621-hd_1280_720_60fps.mp4` | 59,94 | 7 227 | `test` | Réservée à l'évaluation finale |

Les réglages (position de ligne, hystérésis, tolérance, seuils) se font **uniquement** sur `dev`. Ils sont figés avant de lancer l'évaluation `test`. Les clips `dev` ont déjà servi aux réglages de P1 ; seuls les clips `test` donnent une mesure non biaisée.

## Format

```json
{
  "video": "13638303_1280_720_25fps.mp4",
  "split": "test",
  "status": "draft",
  "fps": 25.0,
  "frame_count": 2043,
  "annotated_frames": null,
  "line": {"name": "ligne_principale", "start": [0.0, 500.0], "end": [1280.0, 500.0], "directions": ["in", "out"]},
  "source": "…", "license": "…", "annotator": "…", "annotated_on": "2026-12-15", "notes": "…",
  "events": [
    {"frame_index": 132, "class_name": "car", "direction": "in"},
    {"frame_index": 190, "class_name": "truck", "direction": "out", "note": "partiellement masqué"}
  ]
}
```

| Champ | Règle |
| --- | --- |
| `line` | Pixels de l'image source (1 280 × 720). `directions[0]` = passage du côté négatif vers le côté positif ; pour une ligne tracée de gauche à droite, c'est un déplacement **vers le bas** de l'image. |
| `events[].frame_index` | Première image où le **centre du bord inférieur** du véhicule a dépassé la ligne (même point de référence que le compteur). |
| `events[].class_name` | `car`, `motorcycle`, `bus` ou `truck` (classes COCO du projet). |
| `annotated_frames` | `null` si toute la vidéo est annotée, sinon nombre d'images couvertes depuis 0. Les prédictions au-delà sont ignorées. |
| `status` | `draft` tant que la relecture n'est pas faite ; `validated` après relecture par une seconde personne. Seuls les fichiers `validated` sont évalués par défaut. |

Un fichier dont le nom commence par `_` est ignoré par le chargeur.

## Protocole d'annotation

1. Récupérer les vidéos dans `data/clips/`. Tant qu'aucun remote DVC n'est configuré, `dvc pull` échoue : les restaurer depuis l'historique Git, par exemple `git cat-file blob 3f8afe0:data/clips/<vidéo> > data/clips/<vidéo>`, puis vérifier avec `dvc commit -f data/clips.dvc` (le manifeste ne doit pas changer).
2. Ouvrir l'outil : `python -B -m scripts.annotate_crossings data/annotations/<vidéo>.json --annotator P2`.
3. Touche `l` puis deux clics : placer la ligne en travers de la chaussée, là où les véhicules sont bien visibles et peu masqués. Enregistrer (`s`).
4. Parcourir la vidéo (`espace`, `a`/`d`, `A`/`D`). À chaque passage, se placer sur l'image du franchissement et appuyer sur `c`, `m`, `b` ou `t`. `tab` change le sens courant, `u` annule.
5. Un véhicule compte s'il franchit **le segment** tracé. Un véhicule qui s'arrête sur la ligne puis repart dans le même sens compte une fois.
6. Une seconde personne relit le fichier sur la vidéo. Les désaccords sont tranchés ensemble et notés dans `notes`. Passer ensuite `status` à `validated`.
7. Ne plus modifier la ligne ni les passages d'un fichier `test` validé : toute correction se fait par un commit séparé qui explique la raison.

## État actuel

Les quatre fichiers sont des **brouillons**. `19310840` : ligne placée (y = 520 px), 78 passages saisis sur les images 0 à 1220, sens repris (44 `in`, 34 `out`) dont 12 à vérifier, relecture humaine à faire (voir ses `notes`). Les trois autres : ligne provisoire (y = 500 px), aucun passage saisi. Les vidéos sont désormais disponibles sur le poste de la personne 2 (15/12/2026). La source exacte et la licence des vidéos restent à confirmer (noms au format Pexels).
