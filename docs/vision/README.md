# Vision · détecter et suivre des véhicules

**Personne 1 · branche `feature/ai-vision` · Python 3.12**

À partir d’un MP4 local, le module transmet pour chaque image les observations YOLO et, sur demande, les pistes ByteTrack. Une voiture visible dix images peut produire dix observations. La décision de passage appartient à la personne 2.

| Besoin | Document |
|---|---|
| Comprendre les composants et leur cycle de vie | [Architecture et diagrammes](architecture.md) |
| Brancher un consommateur de données ou d’aperçus | [Guide d’intégration](integration-guide.md) et [contrats](../contrats-interfaces.md) |
| Expliquer les résultats | [Synthèse expérimentale](experimental-results.md), [preuves](evidence/manifest.md) et [protocole détaillé](optimization.md) |
| Préparer la soutenance et la livraison | [Présentation orale](presentation-professeur.md) et [publication ultérieure](publication.md) |

## Qui fait quoi

Le périmètre vision comprend la configuration, les données typées, la détection locale, la lecture séquentielle, le suivi, les annotations, les profils CPU et les mesures. Les autres membres disposent des sorties nécessaires au comptage et à l’évaluation (2), à l’affichage Streamlit (3) et au suivi des expériences (4). Le guide décrit la branche vision. Le [README général](../../README.md) décrit encore l’état de stabilisation du dépôt partagé.

## Préparer le poste

Exécuter les commandes **depuis la racine du dépôt**. Sur le poste de validation, choisir l’interpréteur existant.

```powershell
$py = '.\.venv-validation\Scripts\python.exe'
$clip = 'data/clips/19310840-hd_1280_720_25fps.mp4'
& $py --version
& $py -B -m pip check
```

Sur un autre poste Windows, utiliser CPython 3.12 64 bits et un répertoire d’environnement neuf. Procédure CPU issue du dépôt, non réinstallée pendant la livraison.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.12.1 torchvision==0.27.1
& $py -m pip install --only-binary=:all: -r requirements-dev.txt
& $py -m pip check
$clip = 'data/clips/19310840-hd_1280_720_25fps.mp4'
```

Dans un environnement déjà activé, `$py = 'python'` convient aussi. En terminal POSIX, utiliser par exemple `python -B -m scripts.demo_detection --image yolo/bus.jpg` après l’[installation du projet](../../README.md#installation-sous-linux-et-macos). Les essais de livraison ont été réalisés sous Windows.

### Ressources locales

L’image `yolo/bus.jpg` est versionnée. Les poids et vidéos restent locaux. Contrôler la disponibilité des objets historiques, puis, si nécessaire, suivre la [restauration binaire sans écrasement](../../README.md#récupérer-les-fichiers-depuis-lhistorique-git) depuis un clone autorisé contenant `3f8afe0`. Dans PowerShell non activé, remplacer `python -c` par `& $py -c` dans ce bloc. Si ces objets sont absents, demander au groupe la copie autorisée correspondante. Le détecteur exige les poids historiques et vérifie leur SHA-256 avant chargement.

```powershell
git ls-tree -rl 3f8afe0 data/clips yolo/yolo26n.pt
Get-FileHash -Algorithm SHA256 -LiteralPath yolo/yolo26n.pt
Get-ChildItem -File data/clips/*.mp4
```

Comparer aux [empreintes de validation](evidence/validation.json). Un modèle absent ou modifié doit être diagnostiqué localement. Les démonstrations désactivent le téléchargement automatique de dépendances et utilisent les poids locaux.

## De l’image au suivi

Les trois commandes suivantes utilisent respectivement une image, cinq images sans suivi, puis douze avec suivi. Elles n’écrivent aucun média.

```powershell
& $py -B -m scripts.demo_detection --image yolo/bus.jpg
& $py -B -m scripts.demo_video --video $clip --max-frames 5
& $py -B -m scripts.demo_tracking --video $clip --max-frames 12
```

Le premier essai doit signaler un bus. Le troisième affiche notamment les longueurs de piste. Pour un nouveau rendu annoté, ajouter à la commande de suivi `--output results/essai_suivi.mp4` avec un nom disponible. Le répertoire parent doit exister. Le fichier de démonstration déjà vérifié est `results/vision_final_demo_ids.mp4`, disponible uniquement sur le poste d’origine.

### Choisir un profil

| Profil | Taille demandée | Utilisation conseillée |
|---|---:|---|
| [Référence](../../configs/vision_cpu.toml) | 640 | Analyse, conservation de davantage de petites observations |
| [Rapide](../../configs/vision_cpu_fast.toml) | 480 | Aperçu CPU, avec moins de petites observations sur les extraits de réglage |

Les deux profils utilisent CPU, confiance supérieure à 0,25, fusion des scores et buffer de 30 images. Le second hérite des autres valeurs de `AppConfig`. L’exemple lit le TOML, fixe la vidéo et active le suivi. Il imprime quelques objets et les dimensions de l’aperçu, sans ouvrir de fenêtre.

```powershell
& $py -B -m scripts.demo_vision_integration --config configs/vision_cpu.toml --video $clip --max-frames 12
& $py -B -m scripts.demo_vision_integration --config configs/vision_cpu_fast.toml --video $clip --max-frames 12
```

### Mesurer et comparer

```powershell
& $py -B -m scripts.benchmark_vision $clip --max-frames 8 --threads 4 --trace --image-size 480 640
```

Le script affiche le nouveau dossier sous `results/benchmarks/`. Pour comparer les pistes des deux tailles et rejouer les votes et les buffers de la première, définir `$lot` avec ce dossier. L’exemple sélectionne le dernier dossier horodaté créé par défaut. Vérifier son nom avant la relecture.

```powershell
$lot = (Get-ChildItem -Directory results/benchmarks -Filter '20*' | Sort-Object Name -Descending | Select-Object -First 1).FullName
& $py -B -m scripts.analyze_vision --compare "$lot/trial-001.json" "$lot/trial-002.json"
& $py -B -m scripts.analyze_vision "$lot/trial-001.json"
```

La relecture nécessite `--trace` lors de la mesure. Le [protocole complet](optimization.md#reproduire-depuis-la-racine) décrit les répétitions, l’index de départ, le réglage des seuils et l’étude des tailles. Les sorties brutes restent ignorées par Git.

## Architecture et fichiers

OpenCV décode les images BGR. YOLO26n pré-entraîné, exécuté par Ultralytics et PyTorch, produit les détections. ByteTrack associe ces mêmes observations via des tableaux NumPy et le solveur `lap`. Le pipeline émet les données indépendamment de l’affichage. Le benchmark utilise aussi `psutil` pour la mémoire.

| Emplacement | Rôle |
|---|---|
| [config.py](../../monprojet/config.py) et [contracts.py](../../monprojet/contracts.py) | Chemins, paramètres, types, contrôles et erreurs |
| [detector.py](../../monprojet/detector.py) | [Détection et dessin](detection.md) |
| [pipeline.py](../../monprojet/pipeline.py) | [Lecture, rappels et sortie MP4](pipeline.md) |
| [tracker.py](../../monprojet/tracker.py) | [Associations et identités](tracking.md) |
| [scripts](../../scripts) | Quatre démonstrations, [benchmark](../../scripts/benchmark_vision.py) et [analyse](../../scripts/analyze_vision.py) |
| [configs](../../configs) et [tests](../../tests) | Deux profils et six suites de vision |

## Validation et limites

```powershell
& $py -B -m pytest tests/test_config.py tests/test_contracts.py tests/test_detector.py tests/test_pipeline.py tests/test_tracker.py tests/test_benchmark.py -v -p no:cacheprovider
```

Les 283 tests ont réussi avec les ressources locales. En leur absence, les tests d’intégration concernés sont signalés comme ignorés. Examiner le bilan complet. Les tests synthétiques vérifient aussi des erreurs de décodage et d’écriture.

Sur la vidéo complète de 1 716 images, la boucle a traité 7,88 images/s, avec un pic de mémoire résidente échantillonné de 443,9 Mio. Le CPU testé ne tient pas les 25 images/s de cette source. Des véhicules lointains, des occultations, des changements de catégorie et des doublons restent possibles. Sans annotations indépendantes, les mesures de continuité et de débit ne donnent aucune garantie de précision du comptage.
