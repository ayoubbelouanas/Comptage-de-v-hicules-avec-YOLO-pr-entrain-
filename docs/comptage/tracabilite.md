# Traçabilité — comptage et évaluation (P2)

**Responsable** · Oussama BANANI · **Branche** · `feature/counting-evaluation` · **Base** · `97de443` (`feature/ai-vision`) · **Mise à jour** · 15 décembre 2026

Ce document relie chaque exigence à son code, ses tests et son commit. Il trace aussi les décisions, l'environnement, les données et les écarts connus. Il doit être mis à jour à chaque modification de la partie P2.

## 1. Sources des exigences

| Réf. | Document |
| --- | --- |
| **PR** | Plan de réalisation, fiche « Personne 02 · Comptage et évaluation » (13/12/2026) |
| **EC** | [Étude de conception](../etude-de-conception.md), sections 4 et 5 |
| **CI** | [Contrat d'interfaces](../contrats-interfaces.md), sections 2 et 6 |

## 2. Matrice exigences → réalisation → preuve

| ID | Exigence | Source | Implémentation | Tests | Commit |
| --- | --- | --- | --- | --- | --- |
| C-01 | Ligne virtuelle configurable | PR | `CountingLine`, `CounterConfig` · [counter.py](../../monprojet/counter.py) | `TestCountingLine`, `TestCounterConfig` | `842d518` |
| C-02 | Point de référence du véhicule | PR, CI §2 | `TrackedVehicle.reference_point` (centre bas), utilisé par `LineCounter.update` | `test_downward_crossing_counts_in` | `842d518` |
| C-03 | Détecter le franchissement et sa direction | PR, EC §5 | `signed_distance`, `intersection`, `direction_for`, `observe` | `test_downward_…`, `test_upward_…`, `test_no_crossing_outside_segment` | `842d518` |
| C-04 | Éviter les doubles comptages | PR, EC §5 critère 4 | `repeat_policy`, `_counted` conservé après purge | `test_back_and_forth_is_counted_once_per_track`, `test_counted_track_is_not_recounted_after_purge` | `842d518` |
| C-05 | Gérer les oscillations | PR | `hysteresis_px` (bande morte) | `test_oscillation_inside_dead_band_is_ignored` | `842d518` |
| C-06 | Passages répétés | PR | `once_per_direction` | `test_once_per_direction_allows_return_trip` | `842d518` |
| C-07 | Pertes de piste et occultations | CI §5, EC §5 | `max_gap_frames`, `_purge` | `test_track_gap_longer_than_limit_resets_side`, `test_short_gap_keeps_side` | `842d518` |
| C-08 | Totaux par catégorie et direction | PR | `CountSummary.by_class`, `by_direction`, `by_class_and_direction`, `to_rows` | `TestSummaryAndSerialization`, `test_several_vehicles_and_directions` | `842d518` |
| C-09 | Changement de classe d'un même ID | CI §5 | Vote pondéré `class_votes` | `test_majority_vote_weighted_by_confidence` | `842d518` |
| C-10 | Réinitialiser l'état pour chaque vidéo | CI §6 | `LineCounter.reset`, contrôle d'ordre des images | `TestCounterLifecycle` | `842d518` |
| C-11 | S'intégrer sur `on_frame` sans modifier P1 | CI §6 | `LineCounter.__call__` renvoie `None` | `test_callable_as_on_frame_returns_none` | `842d518` |
| B-01 | Baseline OpenCV de référence | PR, EC §5 | `MotionBaseline`, `CentroidTracker`, `count_video_baseline` · [baseline.py](../../monprojet/baseline.py) | [test_baseline.py](../../tests/test_baseline.py) (14) | `6540b3a` |
| B-02 | Même règle de comptage que YOLO | EC §5 | Réutilise `LineCounter` | `test_moving_square_is_counted_once` | `6540b3a` |
| D-01 | Séparer développement et test | PR, EC §5 | Champ `split`, filtre `load_annotations(split=…)` · [README](../../data/annotations/README.md) | `test_load_filters` | `c3fe992` |
| D-02 | Annoter les franchissements manuellement | PR, EC §4 | Format `VideoAnnotation`, [annotate_crossings.py](../../scripts/annotate_crossings.py) | `test_round_trip`, `test_repository_annotation_files_are_valid` | `c3fe992`, `671645f` |
| D-03 | Comptages de référence et position des lignes | PR | 4 fichiers `data/annotations/*.json` (brouillons) | `test_repository_annotation_files_are_valid` | `c3fe992` |
| D-04 | Documenter sources et licences | PR, EC §4 | Champs `source`, `license` | — | `c3fe992` |
| E-01 | Erreurs absolue et relative | PR, EC §5 | `CountError` | `TestCountError` | `c3fe992` |
| E-02 | Précision et rappel des événements | PR, EC §5 | `match_events`, `VideoEvaluation.precision/recall/f1` | `TestMatching`, `test_metrics` | `c3fe992` |
| E-03 | Doublons et manqués rapportés séparément | EC §5 | `MatchResult.duplicates/spurious/missed` | `test_duplicate_detection_*` | `c3fe992` |
| E-04 | Erreur par classe | EC §5 | `VideoEvaluation.by_class`, `class_accuracy` | `test_metrics` | `c3fe992` |
| E-05 | Critères ≤ 10 % moyen, ≤ 20 % par vidéo | PR, EC §5 critères 1–2 | `AcceptanceCriteria`, `EvaluationSummary` | `TestSummary::test_criteria` | `c3fe992` |
| E-06 | Comparer à la baseline | PR, EC §5 critère 6 | `compare_systems`, `format_markdown_report` | `test_compare_with_baseline_and_report` | `c3fe992` |
| E-07 | Exécuter l'évaluation de bout en bout et tracer les runs | PR, EC §5 protocole | [evaluate_counting.py](../../scripts/evaluate_counting.py) (`run.json` : commit, versions, arguments ; MLflow facultatif) | — (nécessite vidéos et YOLO) | `671645f` |
| V-01 | Tester cas limites, doublons, métriques | PR | 82 tests P2 ; suite complète 365 réussis, 0 ignoré | [evidence/tests-p2.txt](evidence/tests-p2.txt) | `842d518`–`c3fe992` |
| V-02 | Documenter résultats, écarts, limites | PR | [evaluation.md](../evaluation.md), ce document, [compte rendu](CONTRIBUTION_COMPTAGE_EVALUATION.md) | — | commit de documentation |
| R-01 | Rapport chiffré, cibles atteintes | PR | — | — | ⏳ **ouvert** (voir §6) |

## 3. Historique des commits

| Commit | Contenu | Fichiers |
| --- | --- | --- |
| `842d518` | Compteur orienté de franchissements | `monprojet/counter.py`, `tests/test_counter.py` |
| `6540b3a` | Baseline OpenCV | `monprojet/baseline.py`, `tests/test_baseline.py` |
| `c3fe992` | Vérité terrain, appariement, métriques | `monprojet/evaluation.py`, `tests/test_evaluation.py`, `data/annotations/*.json` |
| `671645f` | Outils d'annotation, d'évaluation et de démonstration | `scripts/annotate_crossings.py`, `scripts/evaluate_counting.py`, `scripts/demo_counting.py` |
| `3cdefba` | Documentation, compte rendu, traçabilité, preuve des tests | `docs/evaluation.md`, `docs/comptage/`, `data/annotations/README.md` |
| `acf9ac3` | Suite complète rejouée dans l'environnement épinglé (353 réussis, 12 ignorés) | `docs/comptage/` |
| `c8a97c8` | Ressources restaurées et vérifiées, suite complète 365 réussis, mise à jour de la traçabilité | `docs/comptage/`, `docs/evaluation.md`, `data/annotations/README.md` |
| *ce commit* | Outil d'annotation à la souris ; première annotation de `19310840` (78 passages, brouillon) et contrôle de cohérence | `scripts/annotate_crossings.py`, `data/annotations/19310840-hd_1280_720_25fps.json`, `docs/comptage/tracabilite.md`, `data/annotations/README.md` |

Commande de contrôle : `git log --stat origin/feature/ai-vision..feature/counting-evaluation`.

## 4. Registre des décisions

| # | Décision | Motif | Réversible ? |
| --- | --- | --- | --- |
| DEC-01 | Branche créée depuis `feature/ai-vision` et non depuis `main` | `contracts.py` et `config.py` de P1, dont dépend le compteur, n'existent que sur cette branche ; pas encore de `develop` | Oui : rebase sur `develop` dès sa création |
| DEC-02 | Aucun fichier de P1, P3 ou P4 modifié | Règle « un responsable par fichier » du plan | — |
| DEC-03 | Trois scripts ajoutés dans `scripts/` (dossier P4) | Outils propres à P2 ; aucun script existant modifié | À valider par P4 |
| DEC-04 | Une piste est comptée une seule fois par défaut | Correspond à la vérité terrain (véhicules) | Oui : `repeat_policy` |
| DEC-05 | Split : `12133151`, `19310840` en dev ; `13638303`, `3779621` en test | Les deux premiers ont servi aux réglages de P1 | Oui, avant toute évaluation test |
| DEC-06 | Tolérance d'appariement 15 images | ≈ 0,6 s à 25 images/s ; à confirmer sur dev | Oui : `--tolerance-frames` |
| DEC-07 | Aucun chiffre de performance publié | Pas encore de vérité terrain validée | Levée après R-01 |
| DEC-08 | Ressources restaurées depuis l'historique Git (`3f8afe0`) et non par `dvc pull` | `.dvc/config` ne définit aucun remote : `dvc pull` échoue (« No remote provided ») ; procédure de restauration prévue par le README | Oui : remplacer par `dvc pull` quand OUV-07 sera fermé |
| DEC-10 | Outil d'annotation piloté à la souris (boutons sous la vidéo), clavier facultatif | La saisie au clavier n'a pas fonctionné en pratique (focus de fenêtre) | Oui |
| DEC-11 | Sens de `19310840` laissés tels que saisis, non corrigés d'après YOLO | La vérité terrain doit rester humaine et indépendante du système évalué | — |
| DEC-09 | Modification de `.dvc/.gitignore` faite par DVC (`/cache`) annulée | Fichier de P4 ; le cache est déjà ignoré par `/.dvc/cache/` dans le `.gitignore` racine | — |

## 5. Environnement de développement et de test

| Élément | Environnement `.venv` du poste P2 | Version épinglée du projet |
| --- | --- | --- |
| OS | Windows 11 | — |
| Python | 3.13.14 (3.12 absent du poste) | 3.12 (P1, README) |
| OpenCV | 4.13.0.92 | 4.13.0.92 (`requirements.txt`) |
| NumPy | 2.4.4 | 2.4.4 |
| pytest | 9.0.3 | 9.0.3 (`requirements-dev.txt`) |
| Ultralytics / PyTorch | 8.4.63 / 2.12.1+cpu | 8.4.63 / 2.12.1 |

Installation selon le README (`requirements-dev.txt`, paire PyTorch CPU), `pip check` sans conflit. Seul écart : Python 3.13 au lieu de 3.12. Suite complète avec clips et poids : **365 réussis, 0 échec, 0 ignoré** — [trace](evidence/tests-p2.txt). DVC 3.67.1 installé dans le même environnement (`pip check` sans conflit). Les modules P2 n'utilisent que la bibliothèque standard, NumPy et OpenCV.

## 6. Données et ressources

| Ressource | Emplacement | Versionnée | État |
| --- | --- | --- | --- |
| 4 clips MP4 1280 × 720 | `data/clips/` via `data/clips.dvc` (md5 `5bd38a37…`, 96 Mo) | DVC, pas Git | ✅ Restaurés le 15/12/2026, conformes au manifeste |
| Poids YOLO26n | `yolo/yolo26n.pt` | Non | ✅ Restaurés le 15/12/2026, SHA-256 vérifiée |
| Vérité terrain | `data/annotations/*.json` | Git | 4 brouillons, 0 passage saisi |
| Résultats d'évaluation | `results/evaluation/<split>-<horodatage>/` | Non (`.gitignore`) | Aucun run réel |

### 6.1 Restauration et vérification des ressources (15/12/2026)

1. `dvc remote list` : aucun remote. `dvc pull data/clips.dvc` : échec, aucun fichier téléchargé ni supprimé.
2. Extraction depuis le commit `3f8afe0` (15/11/2026), le dernier à contenir les fichiers dans Git : `git cat-file blob 3f8afe0:<chemin> > <chemin>` pour les 4 clips, `yolo/yolo26n.pt` et `yolo/bus.jpg`.
3. Taille cumulée des clips : 96 112 481 octets, égale au champ `size` de `data/clips.dvc`.
4. `dvc commit -f data/clips.dvc` : manifeste **inchangé** (`git diff` vide), donc empreinte md5 du dossier conforme. `dvc status` : « Data and pipelines are up to date ». Les clips sont dans le cache DVC local.
5. Empreintes SHA-256 identiques à celles de P1 ([validation.json](../vision/evidence/validation.json)) :

| Fichier | SHA-256 |
| --- | --- |
| `12133151-hd_1280_720_60fps.mp4` | `0c52343133d4a8364df1eb64e5e59b9b2448505a6c33273dc2e857325225d27a` |
| `13638303_1280_720_25fps.mp4` | `8d9923dc22cd0a8c480a5e65bc93e8e045277d35dc77b902308dd8338ff375f5` |
| `19310840-hd_1280_720_25fps.mp4` | `0f32cb3fb96b30a857aed6dffd25bb36590af03b5e1af6022b5c669ee2ea83be` |
| `3779621-hd_1280_720_60fps.mp4` | `86cc0ce2fd748e3a6ef791ba288c76bafced539d1b6196dcc9fa409fe05001ca` |
| `yolo26n.pt` | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |

Aucun de ces fichiers n'est commité (`/data/clips/`, `/yolo/*.pt`, `/.dvc/cache/` ignorés).

### 6.2 Première annotation de `19310840` et contrôle de cohérence (15/12/2026)

Annotation à la souris par P2 : **78 passages** (68 `car`, 10 `motorcycle`), images 0 à 1220 (`annotated_frames = 1221`), statut `draft`, ligne y = 520 px de x = 360 à 940.

Contrôle de cohérence (non utilisé pour corriger la vérité terrain) : YOLO26n + ByteTrack + `LineCounter` sur les mêmes 1 221 images, même ligne, tolérance 15 images.

| | `in` | `out` | Total |
| --- | ---: | ---: | ---: |
| Annotation P2 | 78 | 0 | 78 |
| YOLO (contrôle) | 44 | 31 | 75 |

- Sens ignoré : 63 passages appariés, 12 prédits sans correspondance, 15 réels manqués.
- Sens pris en compte : 42 appariés.
- 6 des 9 clics positionnés sont à droite du terre-plein (x > 637, voies `out`) mais saisis `in`.

**Conclusion** : le total tous sens confondus est cohérent ; le sens n'est pas fiable (OUV-08). Ces chiffres ne sont **pas** des résultats d'évaluation : l'annotation n'est ni complète ni relue.

Les annotations ne contiennent ni image, ni plaque, ni donnée personnelle : seulement un numéro d'image, une catégorie et un sens (EC §4).

## 7. Points ouverts

| # | Point | Responsable | Échéance indicative |
| --- | --- | --- | --- |
| ~~OUV-01~~ | ~~Récupération des clips et des poids sur le poste P2~~ — **fermé le 15/12/2026** (voir §6.1, DEC-08) | P2 | — |
| OUV-08 | `19310840` : reprendre le sens des 78 passages (tous saisis `in`), annoter les images 1221–1715, relecture croisée | P2 + relecteur | Avant évaluation |
| OUV-07 | Configurer un stockage DVC partagé (`dvc remote add -d`) pour que `dvc pull` fonctionne sur un nouveau clone | P4 | Sprint 2 |
| OUV-02 | Annotation et relecture croisée des 4 vidéos | P2 + relecteur | Sprint 2–3 |
| OUV-03 | Évaluation `test` et report des chiffres (R-01) | P2 | Sprint 4 |
| OUV-04 | Vérifier source et licence des vidéos | P2 + P4 | Avant la remise |
| OUV-05 | Validation de DEC-03 par P4 et ajout des tests P2 à la CI | P4 | Sprint 3 |
| OUV-06 | Ajouter le contrat `CrossingEvent` / `CountSummary` au contrat d'interfaces commun | P1 + P2 | Avant intégration |
