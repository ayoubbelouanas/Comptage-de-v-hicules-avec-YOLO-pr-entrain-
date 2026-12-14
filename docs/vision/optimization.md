# YOLO26n et ByteTrack sur CPU · validation du 14 décembre 2026

## Décision

Pour conserver des observations de véhicules petits ou éloignés, utiliser [vision_cpu.toml](../../configs/vision_cpu.toml) et `tracking=True`. Le profil explicite les valeurs historiques. Il conserve 640, une confiance strictement supérieure à 0,25, la fusion des scores, un buffer de 30 images et la classe courante. Les contrats et les valeurs par défaut restent inchangés. [vision_cpu_fast.toml](../../configs/vision_cpu_fast.toml) change uniquement la taille à 480 pour un aperçu plus rapide.

La question expérimentale est de savoir si davantage de détections, une rétention plus longue, un vote de catégorie ou une entrée plus petite donnent des pistes plus continues à un coût raisonnable. **Aucune annotation de référence n’est disponible.** Une piste plus longue peut aussi résulter d’une association incorrecte. Les mesures ci-dessous ne quantifient ni la précision ni le nombre de véhicules distincts.

## Protocole reproductible

- Windows 10 build 19045, Intel Core i5-1035G1, 8 processeurs logiques, 15,79 Gio de RAM. Python 3.12.6 dans `.venv-validation`, Ultralytics 8.4.63, Torch 2.12.1+cpu, OpenCV 4.13.0.92, NumPy 2.4.4, lap 0.5.13, psutil 7.2.2 déjà présent.
- Modèle local YOLO26n end-to-end, SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. Classes COCO 2, 3, 5, 7, maximum 300 détections. L’IoU configurée à 0,45 ne déclenche pas de NMS classique dans ce mode. ByteTrack utilise les seuils haut 0,25, bas 0,10, nouvelle piste 0,25 et association 0,80.
- Extraits de réglage 1280 × 720, images 0 à 149 incluses. **J** désigne la route de jour 12133151 à 59,94006 Hz (2,50 s) et **N** la route de nuit 13638303 à 25 Hz (6 s). Les deux autres vidéos sont réservées à la validation. Les 300 premières images de J et N recouvrent donc le réglage.
- Le [benchmark](../../scripts/benchmark_vision.py) reprend les composants de production `open_video`, `VehicleDetector`, `VehicleTracker`, `FrameResult` et éventuellement `annotate_tracks`. Sa boucle instrumentée permet d’avancer séquentiellement jusqu’à `--start`. L’index local et l’horloge repartent à zéro. Une session de chauffe traite trois fois la première image de l’extrait, puis une session neuve mesure chaque image une fois. Un modèle par paire taille/seuil est partagé entre les vidéos, fusions et répétitions. Les appels de chauffe sont hors statistiques.
- `load_s` mesure le chargement du détecteur, très court en cas de réutilisation. `setup_s` inclut ouverture, première lecture, décalage et création des sessions. `warmup_s` mesure la chauffe. `elapsed_s` couvre la boucle avec lectures suivantes, détection, suivi, résultats, statistiques, écriture des traces éventuelles et fermeture. FPS = images / elapsed_s. `total_s` inclut aussi préparation, chargement et chauffe, hors démarrage Python et export du bilan.
- `detection_s` inclut copie, appel du modèle et conversion. Les champs `preprocess_s`, `inference_s` et `postprocess_s` proviennent de `Results.speed` et font déjà partie de cette durée. Les percentiles concernent exclusivement l’inférence. `tracking_s` mesure l’adaptateur et ByteTrack. Les annotations éventuelles sont chronométrées séparément et incluses dans la boucle, sans encodage. Le script de démonstration utilise directement `process_video` et inclut l’encodage.
- Un passage par combinaison, sans annotation, avec traces JSONL pour le réglage uniquement. Les temps varient avec la charge de la machine. La première grille a demandé 4 threads avant le premier appel. Le code installé rétablit 7 threads à l’initialisation CPU. La valeur 4 dans son ancien `environment.json` précède cette réinitialisation. Les essais de taille et de validation appliquent 4 threads après initialisation et vérifient la valeur effective. Ne pas attribuer les écarts entre lots à un seul facteur.

## Seuil et fusion des scores

A = 0,25 avec fusion, B = 0,10 avec fusion, C = 0,25 sans fusion, D = 0,10 sans fusion. Buffer 30, taille 640. Une observation suivie est un couple image-ID publié. Une interruption est une absence suivie du retour du même ID. La durée cumulée additionne les images absentes par ID. Les disparitions sans retour ne sont pas incluses. Les changements comparent deux observations successives du même ID.

| Clip | Essai | YOLO | Suivies | ID | Longueur min / médiane / max | ≤ 3 | Interruptions | Absences (images) | Changements | Inférence (s) | Suivi (s) | FPS |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| J | A | 818 | 700 | 23 | 1 / 8 / 140 | 6 | 41 | 107 | 68 | 22,56 | 0,403 | 6,13 |
| J | B | 1648 | 700 | 23 | 1 / 8 / 140 | 6 | 41 | 107 | 68 | 17,10 | 0,454 | 7,88 |
| J | C | 818 | 753 | 33 | 1 / 5 / 139 | 15 | 60 | 158 | 114 | 18,16 | 0,420 | 7,42 |
| J | D | 1648 | 993 | 23 | 3 / 27 / 145 | 1 | 15 | 87 | 219 | 17,25 | 0,497 | 7,77 |
| N | A | 772 | 665 | 21 | 1 / 17 / 113 | 6 | 30 | 85 | 0 | 21,11 | 0,415 | 6,48 |
| N | B | 1502 | 665 | 21 | 1 / 17 / 113 | 6 | 30 | 85 | 0 | 16,25 | 0,427 | 8,26 |
| N | C | 772 | 738 | 21 | 1 / 22 / 115 | 5 | 39 | 120 | 0 | 21,02 | 0,404 | 6,52 |
| N | D | 1502 | 891 | 18 | 2 / 42,5 / 146 | 2 | 9 | 96 | 6 | 20,77 | 0,491 | 6,55 |

La [relecture](../../scripts/analyze_vision.py) compare exactement les listes ordonnées d’ID, classes, scores et coordonnées, sans arrondi. Entre A et B, les détections diffèrent sur 149 images par clip, mais les pistes sont identiques sur les 300 images. Dans cette version, en seconde association, le coût avec fusion vaut `1 − IoU × confiance`. Pour une confiance inférieure à 0,25 il dépasse 0,75, au-dessus de la limite 0,5. Le seuil abaissé seul ajoute 1560 détections sans effet sur la sortie suivie.

À détections égales, A et C diffèrent sur 146 images de J (dès la 4, indexation à zéro) et 148 de N (dès la 2). Le nombre de pistes publiées change sur 51 et 64 images. La fusion intervient donc aussi quand toutes les observations sont fortes. C et D diffèrent sur 149 images de chaque clip dès l’index 1. D publie 218 puis 149 associations faibles. Il donne 24 interruptions contre 71 en A, mais 225 changements de classe contre 68. Sur N, la durée cumulée d’absence augmente même de 85 à 96 images. D mérite un essai annoté ciblé avant toute adoption.

## Durée de rétention et occultations

Relecture des **mêmes détections A** dans un tracker neuf par valeur distincte. La référence rejouée restitue exactement les sorties originales. Conversion `max(1, round(fps * secondes))` selon l’arrondi Python à l’entier pair en cas de demi-unité. La durée est une option du benchmark. Le contrat historique reste exprimé en images.

| Clip | Durée nominale | Buffer | Perdues moy. / max | Suivies | ID | Retours / absences | Images différentes de A |
|---|---|---:|---|---:|---:|---|---:|
| J | fixe et 0,5 s | 30 | 3,01 / 6 | 700 | 23 | 41 / 107 | 0 |
| J | 1 s | 60 | 4,71 / 8 | 700 | 23 | 41 / 107 | 0 |
| J | 1,5 s | 90 | 6,08 / 11 | 700 | 23 | 41 / 107 | 0 |
| N | fixe (1,2 s) | 30 | 2,70 / 6 | 665 | 21 | 30 / 85 | 0 |
| N | 0,5 s | 12 | 1,48 / 4 | 661 | 22 | 28 / 69 | 11 |
| N | 1 s | 25 | 2,37 / 6 | 665 | 21 | 30 / 85 | 0 |
| N | 1,5 s | 38 | 3,21 / 7 | 665 | 21 | 30 / 85 | 0 |

La plus longue absence suivie d’un retour en A dure 15 images sur chaque extrait, soit 0,25 s sur J et 0,60 s sur N. Elle ne figure plus parmi les retours à 12 images sur N. Moins de retours peut donc masquer une rupture d’ID. Une durée supérieure conserve davantage de candidats perdus, avec un risque de réattribuer un ID ancien à un véhicule voisin. Sur ces séquences, prolonger au-delà de 30 ne change aucune sortie. Les absences réelles ne prouvent pas à elles seules une occultation.

**Contrôle synthétique.** Sur une boîte fixe de confiance 0,90, avec chaque buffer B du tableau et aux deux cadences, l’ID 1 revient après B et B+1 images vides. Après B+2, le premier retour reste non confirmé et l’observation suivante obtient l’ID 2. Dans Ultralytics 8.4.63, le retrait pour ancienneté intervient après association et la fusion des listes déduit les retraits précédents avant d’ajouter les nouveaux. Cette marge d’une image ne garantit aucune récupération sur une boîte en mouvement.

## Catégories et délai de réponse

Le vote reste optionnel et expérimental, dans le script d’analyse. Il lit les pistes enregistrées sans exécuter YOLO. Chaque fenêtre contient les dernières **observations**, absences exclues. Une classe reçoit une voix par observation ou le poids de sa confiance brute. Une égalité favorise la classe à égalité vue le plus récemment. Le résultat séparé `Vote` indique la catégorie et sa part des poids, sans réécrire la confiance, la classe brute, la boîte ni l’ID. Chaque `deque` est bornée. Les ID absents des deux listes de candidats actifs et perdus sont purgés. Une politique neuve est créée à chaque relecture.

| Politique | Changements J / N | Changements J pour 100 transitions | Pic logique J / N (octets) | Temps J / N (µs par observation) |
|---|---|---:|---|---|
| Classe courante (fenêtre témoin de 1) | 68 / 0 | 10,04 | 10488 / 10488 | 11,31 / 11,62 |
| Majorité 5 | 30 / 0 | 4,43 | 14376 / 13780 | 12,95 / 13,11 |
| Majorité 10 | 32 / 0 | 4,73 | 18156 / 17344 | 15,01 / 15,29 |
| Pondéré 5 | 28 / 0 | 4,14 | 14376 / 13780 | 13,00 / 13,18 |
| Pondéré 10 | 26 / 0 | 3,84 | 18156 / 17344 | 14,86 / 15,06 |

Sur J, 700 observations de 23 ID donnent 677 transitions comparables. Sur N toutes les observations A portent déjà la classe voiture. La fenêtre témoin reproduit la sortie brute avec la mécanique du vote. Le pipeline historique ne paie aucun de ces coûts. Les temps couvrent mise à jour et purge, hors lecture et estimation mémoire. La taille logique par `sys.getsizeof` additionne conteneurs et valeurs avec répétition des références partagées. Elle ne mesure pas la RAM réelle du processus.

Le délai mesure le nombre d’observations supplémentaires avant accord avec une nouvelle classe brute tenue au moins dix observations. Sur A, seulement deux séries répondent à cette condition sur J et aucune sur N. Toutes les politiques sont déjà en accord au premier échantillon des deux séries. Sur D de jour, le vote pondéré à 5 présente cinq accords immédiats et trois décalages d’une observation. En simulation, après dix voitures suivies de dix camions de même confiance, la majorité à 5 exige deux observations supplémentaires, le vote à 10 en exige quatre. Le lissage peut donc retarder un changement utile ou prolonger une erreur. La classe publiée reste celle de l’observation courante.

## Taille d’entrée et petits véhicules

Mesure de la forme sur l’entrée du moteur par une sonde PyTorch. Le lot contient une image à trois canaux. Les dimensions H × L sont rectangulaires, adaptées au format source. Les petites boîtes ont une aire strictement inférieure à 1024 pixels² dans l’image 1280 × 720. C’est un indicateur de taille apparente, la distance réelle est inconnue.

| Clip | Taille | H × L | Inférence moy. / médiane / P95 (ms) | FPS | YOLO voiture / moto / bus / camion | Petites | Suivies | ID | Médiane de piste | Interruptions / absences |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---|
| J | 320 | 192 × 320 | 87,71 / 72,92 / 215,44 | 9,72 | 400 / 0 / 12 / 60 | 5 | 338 | 17 | 6 | 20 / 33 |
| J | 480 | 288 × 480 | 89,69 / 76,23 / 160,79 | 9,76 | 569 / 0 / 18 / 94 | 86 | 579 | 22 | 9,5 | 46 / 142 |
| J | 640 | 384 × 640 | 118,56 / 109,14 / 175,25 | 7,60 | 672 / 0 / 36 / 110 | 187 | 700 | 23 | 8 | 41 / 107 |
| N | 320 | 192 × 320 | 55,56 / 47,18 / 98,38 | 15,08 | 272 / 0 / 0 / 0 | 1 | 231 | 11 | 17 | 11 / 40 |
| N | 480 | 288 × 480 | 101,45 / 84,62 / 207,84 | 8,74 | 446 / 0 / 0 / 0 | 95 | 398 | 14 | 28,5 | 20 / 40 |
| N | 640 | 384 × 640 | 128,65 / 105,33 / 254,11 | 7,09 | 772 / 0 / 0 / 0 | 224 | 665 | 21 | 17 | 30 / 85 |

Sur 300 images cumulées, les cadences calculées sur la somme des durées sont de 11,82, 9,22 et 7,34 images/s pour 320, 480 et 640. Le profil 480 améliore le débit des deux clips et conserve davantage de petites observations que 320 (181 contre 6). Cependant, 640 en produit 411. En particulier, 480 ne restitue que 446 observations nocturnes contre 772 à 640. Une médiane de piste élevée peut venir de la disparition des pistes brèves. Ces volumes ne mesurent pas le rappel. L’écart minime entre 320 et 480 de jour doit être interprété avec prudence compte tenu des P95 et du passage unique.

## Pistes de une à trois observations

Inspection des 12 pistes courtes de A dans des recadrages de la vidéo source autour de leur première apparition, avec cinq images avant et après lorsque disponibles. Comparaison avec les coordonnées enregistrées. Les indices commencent à zéro.

| Cas | Ce que montrent les images et les traces |
|---|---|
| J, ID 52, images 70–72 | Une voiture sombre quitte le bord inférieur. La boîte déjà tronquée diminue. Le véhicule est visible avant cette courte piste. |
| J, ID 4 puis 24 | Une petite voiture rouge s’éloigne. Les positions aux images 0 puis 26–28 suggèrent une fragmentation possible. |
| J, ID 57 puis 103 | À 75, les ID 2 et 57 recouvrent presque le même véhicule. À 121, la voiture ID 2 occupe environ (185,549,316,653) et le camion ID 103 (187,549,316,652). Doublon et ambiguïté de classe plausibles. |
| J, ID 119 | Apparition à 149, dernière image mesurée. L’extrait peut tronquer une piste. |
| N, ID 59, image 85 | La voiture proche du bord inférieur porte également l’ID 5 avec une boîte très voisine. |
| N, ID 51, 72, 84, 99, 106 | Le trafic reste visible autour des brèves observations. Phares, superpositions et petites silhouettes rendent les correspondances incertaines. L’ID 84 réapparaît à 110, 112 et 114 dans une zone où plusieurs voitures se chevauchent. |

Conserver les observations brutes. Une confirmation supplémentaire de quatre observations aurait écarté les 12 pistes courtes et retardé les autres. Un véhicule entrant près de la future ligne pourrait la franchir avant confirmation. Les doublons et les trajectoires tronquées méritent une vérification humaine avec des annotations de référence avant de choisir une règle.

## Validation prolongée

Référence 640 sans trace ni annotation, un seul appel mesuré au moteur par image. Les quatre limites de 300 images sont atteintes avec `max_frames`. Le temps total inclut chargement, préparation et chauffe. Le premier passage charge le modèle en 10,036 s, les trois suivants le réutilisent. Les FPS portent sur la boucle.

| Clip | Images | Total (s) | Boucle (s) | Inférence (s) | Suivi (s) | FPS | ID | Pic actives / perdues / retirées | RSS début / pic / fin (Mio) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 12133151 | 300 | 49,52 | 38,43 | 34,77 | 0,745 | 7,81 | 36 | 9 / 8 / 207 | 424,3 / 440,3 / 440,3 |
| 13638303 | 300 | 43,71 | 43,20 | 39,13 | 0,859 | 6,94 | 28 | 9 / 6 / 162 | 426,4 / 438,5 / 438,5 |
| 19310840 | 300 | 44,78 | 44,21 | 39,96 | 1,039 | 6,79 | 42 | 13 / 10 / 207 | 426,6 / 441,9 / 441,9 |
| 3779621 | 300 | 43,43 | 43,04 | 38,82 | 1,122 | 6,97 | 41 | 16 / 12 / 243 | 427,4 / 440,8 / 440,8 |
| 19310840 intégrale | 1716 | 225,18 | 217,79 | 196,48 | 4,821 | 7,88 | 159 | 16 / 11 / 1000 | 424,6 / 443,9 / 396,8 |

**Lecture intégrale dans une nouvelle session.** Le fichier le plus court en nombre d’images, 19310840, dure 68,64 s à 25 images/s. Les 300 premières images recouvrent le passage court. Le décodeur a livré les 1716 images annoncées, avec 1716 appels mesurés au modèle, puis `end_of_stream`. Le chargement a pris 6,248 s, la préparation 0,508 s et la chauffe 0,634 s. On relève 11549 observations YOLO, 10550 suivies, 35 pistes courtes et 261 interruptions. L’inférence médiane prend 102,15 ms et le P95 198,10 ms.

| Image | 0 | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1716 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RSS (Mio) | 424,6 | 440,5 | 441,3 | 442,0 | 442,2 | 443,2 | 443,2 | 396,8 |
| Pistes retirées en mémoire | 0 | 156 | 373 | 487 | 713 | 968 | 1000 | 1000 |

Entre les images 250 et 1500, la hausse observée est de 2,7 Mio. Le dernier échantillon suit la fermeture du décodeur. La liste des retraits atteint son plafond. Aucun emballement mémoire n’apparaît sur cette vidéo. Un essai de cette durée ne permet pas d’exclure une fuite sur plusieurs heures.

Sur les quatre extraits, 1200 images demandent 168,885 s de boucle, soit 7,11 images/s. L’inférence représente 152,675 s (90,4 %) et ByteTrack 3,765 s (3,14 ms/image). Ce CPU ne suit pas en temps réel la cadence des vidéos. Les chronométrages dépendent de la charge du poste, des véhicules visibles et de l’instrumentation. Les temps des premiers essais de suivi ne sont pas une base de comparaison contrôlée.

La mémoire résidente du processus est mesurée avec psutil après chauffe, toutes les 50 images et à la fin. Un pic entre deux mesures peut échapper à l’échantillonnage. Les maxima des listes ByteTrack sont contrôlés à chaque image. Les actives incluent les pistes encore non confirmées. Les retirées sont conservées dans une liste plafonnée à 1000 entrées par `merge_track_pools` dans la version installée. Il ne s’agit pas de 1000 véhicules confirmés.

Le benchmark conserve les durées scalaires d’inférence pour calculer des percentiles exacts, un bilan par ID et des échantillons périodiques. Ces statistiques croissent avec la session. Aucune liste d’images ni de `FrameResult` n’est conservée. Une trace JSONL facultative est écrite au fil de l’eau. Les votes ne sont pas activés dans la validation prolongée. La lecture OpenCV ne permet pas toujours de distinguer fin normale et décodage interrompu. Comparer le nombre effectivement lu aux métadonnées lorsqu’elles existent.

## Reproduire depuis la racine

Le 14 décembre 2026, les 267 tests initiaux ont réussi avant modification. La suite finale a validé 283 tests en 56,52 s sans échec ni test ignoré, dont les 16 contrôles de [test_benchmark.py](../../tests/test_benchmark.py). Les tests réels couvrent le modèle local, les quatre vidéos, la relecture d’une trace et les callbacks. Les tests sur boîtes synthétiques isolent notamment l’expiration des pistes, le plafond de 1000 retraits et le comportement sur les scores faibles.

Les noms de dossiers doivent être nouveaux. Les fichiers de mesure locaux de cette étude sont dans `results/benchmarks/{grid,sizes,validation,complete}`, ignorés par Git. Chaque essai produit un bilan JSON et une ligne CSV avec les paramètres effectivement utilisés. La première grille s’exécute sans imposer le nombre de threads pour retrouver le comportement CPU initial. Les numéros des essais en J sont 001 (A), 002 (C), 005 (B) et 006 (D). En N ils sont 003, 004, 007 et 008.

```powershell
$py = '.\.venv-validation\Scripts\python.exe'
$j = 'data/clips/12133151-hd_1280_720_60fps.mp4'
$n = 'data/clips/13638303_1280_720_25fps.mp4'
$v = 'data/clips/19310840-hd_1280_720_25fps.mp4'
$r = 'data/clips/3779621-hd_1280_720_60fps.mp4'
& $py -B -m scripts.benchmark_vision $j $n --name grille2 --max-frames 150 --trace --confidence 0.25 0.10 --fuse-score true false
$g = 'results/benchmarks/grille2'
& $py -B -m scripts.analyze_vision "$g/trial-001.json" "$g/trial-003.json"
& $py -B -m scripts.analyze_vision --compare "$g/trial-001.json" "$g/trial-005.json"
& $py -B -m scripts.analyze_vision "$g/trial-006.json" "$g/trial-008.json"
& $py -B -m scripts.benchmark_vision $j $n --threads 4 --trace --name tailles2 --image-size 320 480 640
& $py -B -m scripts.benchmark_vision $j $n $v $r --threads 4 --name validation2 --max-frames 300
& $py -B -m scripts.benchmark_vision $v --threads 4 --name complete2 --full
& $py -B -m scripts.demo_vision_integration --video $v --max-frames 200 --output results/vision_final_demo_2.mp4
& $py -B -m scripts.demo_vision_integration --video $n --config configs/vision_cpu_fast.toml --max-frames 30
& $py -B -m pytest tests/test_config.py tests/test_contracts.py tests/test_detector.py tests/test_pipeline.py tests/test_tracker.py tests/test_benchmark.py -q -p no:cacheprovider
```

Pour modifier l’extrait, utiliser par exemple `--start 50 --max-frames 150 --repeats 3`. Pour le buffer, choisir `--track-buffer 30` ou `--buffer-seconds 0.5`. Les autres options comprennent `--annotate`, `--warmup`, `--track-high-thresh`, `--track-low-thresh`, `--new-track-thresh` et `--match-thresh`. Avec des mesures répétées, conserver le même réglage de threads et alterner l’ordre des tailles entre séries.

## Intégration

La démonstration locale à présenter est `results/vision_final_demo_ids.mp4`. Elle utilise les images 0 à 199 de 19310840 en 1280 × 720 à 25 images/s. Les 200 images ont été redécodées, soit 8 secondes. L’aperçu, les objets structurés, la progression jusqu’à 100 % et le résumé final ont été reçus dans la même session. La première sortie `vision_final_demo.mp4` est conservée à titre de comparaison.

Sur le premier rendu, certains contours traversaient les textes. Le dessin place désormais les libellés en dernier et cherche aussi de la place de part et d’autre des boîtes pour dégager les points de référence. Le contrôle visuel aux images 0, 50, 100, 150 et 199 montre des libellés lisibles. Dans les scènes denses, le placement reste un compromis. Des véhicules visibles au loin ou une moto présente au premier plan n’ont pas systématiquement de piste publiée.

Le [consommateur fictif](../../scripts/demo_vision_integration.py) reçoit les détections et les pistes dans `on_frame`. Chaque `TrackedVehicle.to_dict()` expose `track_id`, `class_id`, `class_name`, `confidence`, `bbox`, `reference_point`, `frame_index` et `timestamp_seconds`. L’ID est local à la vidéo. L’aperçu BGR annoté passe séparément dans `on_preview`, la progression et la raison d’arrêt dans `on_progress`. La fonction renvoie un `VideoSummary`. Seuls les premiers exemples sont affichés. Voir les [contrats](../contrats-interfaces.md) pour les unités et l’arrêt demandé par le consommateur.

Les sondes du benchmark accèdent au prédicteur et aux listes internes de la version installée. Revérifier formes, règles d’association et limites de conservation en cas de changement de version. Toute décision sur la qualité des associations, le choix d’une classe ou le comptage nécessitera des séquences de référence annotées indépendantes.
