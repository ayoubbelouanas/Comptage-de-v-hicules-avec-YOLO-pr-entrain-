# Ma contribution : comptage et évaluation

**Auteur** · Oussama BANANI (personne 2) · **Branche** · `feature/counting-evaluation` · **Base** · `feature/ai-vision` `97de443` · **Date** · 15 décembre 2026

J'ai développé la partie qui transforme les trajectoires produites par la personne 1 en **passages comptés** par catégorie et par sens. J'ai aussi écrit les outils qui mesurent la fiabilité de ce comptage par rapport à une vérité terrain manuelle et à une baseline OpenCV. La [méthode détaillée](../evaluation.md) et la [matrice de traçabilité](tracabilite.md) complètent ce compte rendu.

## 1. Mission et livrables

D'après la fiche de responsabilité P2 du plan de réalisation, voici l'état de chaque livrable.

| Livrable attendu | Réalisé | État |
| --- | --- | --- |
| Ligne virtuelle configurable et point de référence | [`CountingLine`](../../monprojet/counter.py), centre bas de la boîte | ✅ |
| Détection des franchissements et de leur sens | `LineCounter.observe`, intersection de segments | ✅ |
| Éviter doubles comptages, oscillations, passages répétés | Bande morte, `once_per_track`, mémoire des pistes comptées | ✅ |
| Totaux par catégorie et par sens | [`CountSummary`](../../monprojet/counter.py) | ✅ |
| Baseline OpenCV | [`MotionBaseline`](../../monprojet/baseline.py) | ✅ |
| Erreurs absolues et relatives, précision et rappel | [`evaluation.py`](../../monprojet/evaluation.py) | ✅ |
| Comparaison YOLO / baseline aux critères | `summarize`, `compare_systems`, [`evaluate_counting.py`](../../scripts/evaluate_counting.py) | ✅ outil prêt |
| Séparation dev / test, format de vérité terrain | [`data/annotations/`](../../data/annotations/README.md) | ✅ |
| Annotation manuelle des franchissements | [Outil](../../scripts/annotate_crossings.py) prêt, 4 fichiers brouillons | ⏳ vidéos disponibles, saisie à faire |
| Tests des cas limites et des métriques | 82 tests ([preuve](evidence/tests-p2.txt)) | ✅ |
| Rapport chiffré | [`docs/evaluation.md`](../evaluation.md) §7 | ⏳ après annotation |

## 2. Démarche

1. **Lecture du contrat.** J'ai d'abord étudié le [contrat d'interfaces](../contrats-interfaces.md) et le code de P1. Le pipeline appelle `on_frame(FrameResult)` à chaque image. Chaque `TrackedVehicle` fournit `track_id`, classe, confiance et `reference_point`. J'ai donc construit le compteur comme un **objet appelable** que l'on branche directement sur `on_frame`, sans modifier le code de P1.
2. **Compteur sur données simulées.** Comme le prévoit le planning, j'ai commencé avec des trajectoires synthétiques : véhicules qui descendent, montent, oscillent sur la ligne, font demi-tour, disparaissent puis réapparaissent, changent de classe. Chaque règle de décision correspond à au moins un test.
3. **Baseline.** J'ai écrit une référence volontairement simple : mouvement par soustraction de fond, suivi par centroïde. Elle réutilise **le même compteur** que le système YOLO, ce qui garantit que la comparaison ne mesure que la différence entre détection/suivi par apprentissage profond et détection de mouvement.
4. **Évaluation.** J'ai défini un format de vérité terrain avec ses métadonnées de traçabilité (split, statut, source, licence, annotateur, date). J'ai ensuite implémenté l'appariement des événements et toutes les métriques et critères de l'étude de conception.
5. **Outils.** Un outil d'annotation au clavier, un script d'évaluation qui enregistre commit, versions et paramètres de chaque run (et MLflow en option), et un script de démonstration.

## 3. Choix techniques et justification

| Choix | Pourquoi | Alternative écartée |
| --- | --- | --- |
| Centre bas de la boîte | Repère au sol commun avec P1 ; moins décalé par la hauteur d'un camion | Centre géométrique |
| Intersection avec le **segment** | Ne pas compter un véhicule qui passe à côté de la ligne tracée | Signe seul par rapport à la droite infinie |
| Bande morte de 4 px | Les boîtes tremblent de quelques pixels d'une image à l'autre | Lissage de trajectoire (plus complexe, introduit du retard) |
| Une piste = un passage | La vérité terrain compte des véhicules, pas des allers-retours | Compter chaque changement de côté |
| `max_gap_frames = 30` | Aligné sur `track_buffer=30` de ByteTrack (P1) | Valeur indépendante |
| Vote pondéré par la confiance | P1 a mesuré des changements de classe pour un même ID | Classe de la dernière observation |
| Appariement glouton, même sens, tolérance de 15 images | Simple, explicable, assez précis pour des passages espacés | Appariement optimal hongrois (gain négligeable ici) |
| FP séparés en doublons / fausses détections | L'étude demande de rapporter les doubles comptages séparément | Un seul total de FP |

## 4. Validation

- **82 tests** P2 : 40 pour le compteur, 28 pour l'évaluation, 14 pour la baseline. Ils tournent en moins de 2 s sans modèle ni vidéo réelle. Ils font partie de la suite complète du dépôt ([trace complète](evidence/tests-p2.txt)).
- La baseline est testée sur des images et une vidéo MP4 **synthétiques** : un carré qui traverse la ligne est compté exactement une fois, et une scène fixe ne donne aucun passage.
- Suite complète du dépôt dans l'environnement épinglé (`.venv`, PyTorch 2.12.1 CPU, Ultralytics 8.4.63, OpenCV 4.13.0) : **365 tests réussis, 0 échec, 0 ignoré**, tests d'intégration YOLO sur les vraies vidéos compris. Mes modifications ne touchent aucun fichier de P1.

## 5. Ce qui reste à faire

Les quatre vidéos et les poids YOLO ne sont pas dans Git et le projet n'a pas encore de stockage DVC partagé : `dvc pull` ne peut rien télécharger. Je les ai restaurés depuis l'historique Git et vérifiés contre le manifeste DVC et les empreintes SHA-256 de P1 ([détail](tracabilite.md#61-restauration-et-vérification-des-ressources-15122026)). **Je n'ai pas encore de chiffre réel de performance du comptage**, faute de vérité terrain, et je n'en annonce aucun. Il reste à :

1. ~~récupérer les clips~~ (fait le 15/12/2026) ;
2. placer la ligne et annoter les passages des quatre vidéos, avec relecture croisée ;
3. régler les paramètres sur `dev`, les figer, puis lancer `python -B -m scripts.evaluate_counting --split test --mlflow` ;
4. reporter les chiffres et la comparaison avec la baseline dans [`docs/evaluation.md`](../evaluation.md) §7.

## 6. Coordination

- **P1** : aucune modification de ses fichiers. Je consomme `FrameResult` / `TrackedVehicle` tels que définis dans `contracts.py`.
- **P3** : `CountSummary.to_rows()` fournit directement les lignes `catégorie, sens, nombre` pour l'export CSV, et `to_dict()` le JSON pour le tableau de bord.
- **P4** : `evaluate_counting.py --mlflow` enregistre paramètres, métriques et artefacts. J'ai ajouté trois scripts dans `scripts/` (dossier de P4) sans modifier les existants.
