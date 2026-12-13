# Comptage de véhicules avec YOLO pré-entraîné

## Présentation et problématique

Ce projet universitaire est le projet 8 du cours **Développement et déploiement d’applications intelligentes (S2)**. Il vise à aider un gestionnaire de trafic à mesurer le volume et la composition du trafic pendant une période filmée. Le comptage manuel prend du temps. Un passage oublié sous-estime le trafic et un véhicule recompté le surestime. Les chiffres produits serviront à une analyse humaine.

## Objectifs et fonctionnalités prévues

- Importer une vidéo MP4 filmée par une caméra fixe et définir une ligne virtuelle ainsi qu’un sens de passage.
- Détecter les voitures, motos, bus et camions avec YOLO26n, puis associer les détections entre images avec ByteTrack.
- Compter les franchissements orientés et afficher la vidéo annotée, le total et les résultats par classe dans Streamlit.
- Exporter les statistiques agrégées en CSV et mesurer l’erreur de comptage par rapport aux annotations manuelles et à une méthode OpenCV de référence.

## État d’avancement

La préparation locale est vérifiable sur CPU avec Python 3.12. L’image `yolo/bus.jpg` et la prédiction historique `runs/detect/predict/bus.jpg` figurent dans Git. Un essai isolé avec les poids historiques et le filtre des quatre classes a conservé un bus sur cette image. OpenCV a lu la première image des quatre clips. Ces contrôles ne mesurent pas la précision du comptage.

Les modules de `monprojet/`, `ui/app.py` et `tests/__init__.py` contiennent uniquement leur description. Le pipeline vidéo, le suivi, le comptage, l’interface, l’export et les tests fonctionnels restent à développer. Il n’y a pas encore de commande de lancement de l’application. Voir [l’étude de conception](docs/etude-de-conception.md).

**Après un clonage**, installer les dépendances puis récupérer les fichiers locaux comme indiqué ci-dessous. Le commit `3fed715` a retiré les quatre MP4 et le modèle de la version courante de Git. DVC décrit les vidéos. MLflow permet d’archiver une copie des poids déjà récupérés.

## Architecture générale prévue

```mermaid
flowchart LR
    video[Vidéo MP4] --> opencv[OpenCV]
    opencv --> yolo[YOLO26n]
    yolo --> bytetrack[ByteTrack]
    bytetrack --> line[Franchissement de ligne]
    line --> stats[Statistiques]
    stats --> streamlit[Streamlit]
    streamlit --> csv[Export CSV]
```

## Technologies et dépendances

| Besoin | Outil retenu |
| --- | --- |
| Exécution | Python 3.12 en 64 bits |
| Détection | Ultralytics et YOLO26n, exécutés avec PyTorch et Torchvision |
| Traitement vidéo et calcul | OpenCV et NumPy |
| Suivi | ByteTrack fourni par Ultralytics, avec `lap` pour associer les détections aux pistes |
| Interface et export | Streamlit et le module `csv` de la bibliothèque standard Python |
| Tests | Pytest dans `requirements-dev.txt` |
| Archivage des poids et gestion des données | MLflow et DVC dans `requirements-mlops.txt` |

[requirements.txt](requirements.txt) fixe sept dépendances directes. Pour les tests, [requirements-dev.txt](requirements-dev.txt) inclut ces sept paquets et fixe Pytest une seule fois. Pip résout les dépendances indirectes. Conserver les versions effectivement installées et le matériel utilisé avec les futurs résultats. Le suivi prévu utilise [ByteTrack via Ultralytics](https://docs.ultralytics.com/modes/track/). OpenCV suffit pour la lecture et les annotations prévues.

## Structure du projet

```text
.
├── .dvc/config                 # Configuration DVC du groupe
├── .github/workflows/ci.yml     # Fichier vide réservé à l’intégration continue
├── data/
│   ├── annotations/            # Futurs relevés manuels de franchissements
│   ├── clips.dvc               # Manifeste des quatre vidéos
│   └── clips/                  # MP4 locaux ignorés par Git
├── docs/
│   ├── adr/                    # Futures décisions d’architecture
│   └── etude-de-conception.md
├── monprojet/
│   ├── __init__.py
│   ├── config.py               # Paramètres et chemins
│   ├── detector.py             # Détection et classification YOLO
│   ├── tracker.py              # Suivi et identifiants
│   ├── counter.py              # Franchissements et doublons
│   ├── pipeline.py             # Orchestration vidéo
│   ├── baseline.py             # Méthode de comparaison OpenCV
│   ├── evaluation.py           # Métriques et vérité terrain
│   └── export.py               # Export des statistiques
├── results/                     # Futurs CSV et vidéos annotées, générés localement
├── runs/detect/predict/bus.jpg   # Prédiction historique conservée dans Git
├── scripts/log_yolo_model.py     # Archivage local avec MLflow
├── tests/__init__.py
├── ui/app.py                     # Future interface Streamlit
├── yolo/
│   ├── bus.jpg
│   ├── initialtest.ipynb         # Fichier vide réservé à un notebook
│   └── yolo26n.pt               # Poids locaux ignorés par Git
├── .env.example                 # Réservé aux futurs paramètres locaux
├── .gitignore
├── Dockerfile                   # Fichier vide réservé au déploiement
├── docker-compose.yml           # Fichier vide réservé au déploiement
├── requirements.txt
├── requirements-dev.txt
├── requirements-mlops.txt
└── README.md
```

Le dépôt contient le squelette Python et les trois fichiers de dépendances. Les fichiers `.gitkeep` conservent les emplacements des annotations, des ADR et des résultats. Les nouvelles sorties sous `runs/` et `results/` sont ignorées. Les anciens répertoires vides `projet_a_completer/` et `monprojet/api/` peuvent être absents après clonage.

## Prérequis

Utiliser Git et CPython 3.12 en 64 bits depuis la racine du dépôt. Prévoir un accès à PyPI et, sous Windows ou Linux, à l’index CPU de PyTorch. Utiliser un nouvel environnement si `.venv` existe déjà. Le contrôle local a été réalisé sous Windows x86-64 sur CPU. Les variantes Linux x86-64 et macOS Apple Silicon ci-dessous restent à vérifier sur ces plateformes.

## Installation sous Windows PowerShell

### Création et activation de l’environnement virtuel

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Si PowerShell bloque le script d’activation, utiliser directement `.\.venv\Scripts\python.exe` à la place de `python` dans les commandes suivantes.

### Installation des dépendances sur CPU

```powershell
python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.12.1 torchvision==0.27.1
python -m pip install --only-binary=:all: -r requirements-dev.txt
```

## Installation sous Linux et macOS

### Création et activation de l’environnement virtuel

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Sous Linux, la distribution peut fournir le module `venv` dans un paquet système séparé.

### Installation des dépendances sous Linux sur CPU

```bash
python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.12.1 torchvision==0.27.1
python -m pip install --only-binary=:all: -r requirements-dev.txt
```

### Installation des dépendances sous macOS sur Apple Silicon

```bash
python -m pip install --only-binary=:all: -r requirements-dev.txt
```

Sous Windows et Linux, la première commande installe les deux paquets CPU. La seconde installe leurs dépendances et le reste de l’environnement via PyPI. `requirements-dev.txt` inclut `requirements.txt`. Pour installer uniquement les dépendances de l’application, utiliser `-r requirements.txt` dans la dernière commande de la procédure choisie.

### Option GPU NVIDIA sous Windows et Linux

Créer un environnement distinct, par exemple `.venv-cuda`, et l’activer. Choisir une variante CUDA compatible avec le pilote NVIDIA dans la section PyTorch 2.12.1 de la documentation officielle. Remplacer la commande d’installation de la paire CPU par celle de la paire CUDA `torch==2.12.1` et `torchvision==0.27.1`, puis installer les dépendances du projet. Vérifier la disponibilité du GPU avec `python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"`. [Commandes officielles PyTorch pour CUDA](https://pytorch.org/get-started/previous-versions/#v2121).

## Vérification de l’environnement

Depuis la racine du dépôt, après l’installation de développement, vérifier Python, les dépendances, la syntaxe et les versions qui s’importent.

```bash
python --version
python -m pip check
python -m compileall -q monprojet tests ui scripts
python -c "import cv2, lap, monprojet, numpy, pytest, streamlit, torch, torchvision, ultralytics; from importlib.metadata import version; packages = ('opencv-python', 'lap', 'numpy', 'pytest', 'streamlit', 'torch', 'torchvision', 'ultralytics'); print(dict((name, version(name)) for name in packages))"
```

En développement, `python -m pytest -q tests` renvoie actuellement le code 5 car aucun test n’est défini. La réussite des imports ne valide pas l’application.

## Ressources locales et reproductibilité

### Récupérer les fichiers depuis l’historique Git

Utiliser un clone qui contient le commit `3f8afe0` et ses objets binaires. Vérifier d’abord la liste depuis la racine du dépôt.

```bash
git ls-tree -rl 3f8afe0 data/clips yolo/yolo26n.pt
```

La liste doit contenir quatre MP4 et un fichier `.pt`. Si l’historique est incomplet, utiliser un clone complet autorisé du groupe. Avec Python activé, exécuter le bloc suivant dans PowerShell ou Bash. La lecture binaire évite les conversions de texte de PowerShell. Le script vérifie les fichiers déjà présents et s’arrête en cas de différence sans écraser le fichier concerné.

```bash
python -c "
from pathlib import Path
import hashlib
import subprocess
rev = '3f8afe0'
clips = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', rev, 'data/clips']).decode().splitlines()
paths = ['yolo/yolo26n.pt', *clips]
if len(clips) != 4 or any(Path(p).parent != Path('data/clips') or not p.endswith('.mp4') for p in clips):
    raise SystemExit('Liste de clips inattendue')
for name in paths:
    path = Path(name)
    data = subprocess.check_output(['git', 'cat-file', 'blob', rev + ':' + name])
    digest = hashlib.sha256(data).hexdigest()
    if name == paths[0] and digest != '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef':
        raise SystemExit('Empreinte YOLO inattendue')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as target:
            target.write(data)
    if path.read_bytes() != data:
        raise SystemExit('Fichier différent, laissé intact : ' + name)
    print(name, len(data), digest)
"
```

Les cinq fichiers restent locaux et ignorés par Git. Si les vidéos sont déjà accessibles via un stockage DVC du groupe, on peut les récupérer en premier avec DVC. Le bloc ci-dessus convient à la révision historique du manifeste. Pour récupérer uniquement les poids, remplacer la ligne `paths = ['yolo/yolo26n.pt', *clips]` par `paths = ['yolo/yolo26n.pt']`.

### Modèle YOLO26n

Le modèle de détection pré-entraîné `yolo/yolo26n.pt` occupe 5 544 453 octets. Son SHA-256 historique est `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. Les classes retenues sont `car` (2), `motorcycle` (3), `bus` (5) et `truck` (7). Aucun réentraînement n’est prévu en première version.

Contrôler la présence du fichier avant de charger le modèle sur CPU.

```bash
python -c "from pathlib import Path; from ultralytics import YOLO; path = Path('yolo/yolo26n.pt'); assert path.is_file(), path; model = YOLO(str(path)).to('cpu'); assert model.task == 'detect'; assert [model.names[i] for i in (2, 3, 5, 7)] == ['car', 'motorcycle', 'bus', 'truck']; print('YOLO26n OK')"
```

Avant toute diffusion, vérifier les conditions applicables au code et aux poids. [Fiche YOLO26](https://docs.ultralytics.com/models/yolo26/) · [Publication des poids](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [Licences Ultralytics](https://www.ultralytics.com/license).

### Vidéos et annotations

| Clip historique | Résolution | FPS | Durée | Octets |
| --- | --- | ---: | ---: | ---: |
| `12133151-hd_1280_720_60fps.mp4` | 1280 × 720 | 59,94 | 30,85 s | 11 824 209 |
| `13638303_1280_720_25fps.mp4` | 1280 × 720 | 25 | 81,72 s | 13 310 862 |
| `19310840-hd_1280_720_25fps.mp4` | 1280 × 720 | 25 | 68,64 s | 25 303 533 |
| `3779621-hd_1280_720_60fps.mp4` | 1280 × 720 | 59,94 | 120,57 s | 45 673 877 |

Le manifeste [data/clips.dvc](data/clips.dvc) décrit quatre fichiers pour 96 112 481 octets, avec l’empreinte `5bd38a37edfea752c576d0d91eea45a9.dir`. Les sources, les droits de réutilisation et les conditions de redistribution restent à consigner pour chaque clip. Les annotations manuelles iront dans `data/annotations/`. La séparation entre vidéos de réglage et de test reste à établir.

Pour vérifier l’ouverture et la première image sans parcourir les vidéos, utiliser l’environnement applicatif.

```bash
python -c "
from pathlib import Path
import cv2
clips = sorted(Path('data/clips').glob('*.mp4'))
assert len(clips) == 4 and sum(p.stat().st_size for p in clips) == 96112481
for path in clips:
    video = cv2.VideoCapture(str(path))
    ok, frame = video.read()
    video.release()
    assert ok and frame.shape[:2] == (720, 1280), path
    print(path.name, 'OK')
"
```


## DVC et MLflow

### Installer les outils

Les commandes suivantes utilisent [requirements-mlops.txt](requirements-mlops.txt). Pour préserver l’environnement applicatif, créer un environnement dédié dans un **autre terminal**, à la racine du projet.

Sous Windows PowerShell

```powershell
py -3.12 -m venv .venv-mlops
.\.venv-mlops\Scripts\Activate.ps1
```

Sous Linux ou macOS

```bash
python3.12 -m venv .venv-mlops
source .venv-mlops/bin/activate
```

Dans l’environnement dédié

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-mlops.txt
python -m pip check
python -m dvc --version
python -c "import mlflow; print(mlflow.__version__)"
```

Pour disposer aussi d’Ultralytics dans un même environnement neuf, installer d’abord la paire PyTorch CPU ci-dessus sous Windows ou Linux, puis exécuter `python -m pip install -r requirements-dev.txt -r requirements-mlops.txt` et `python -m pip check`. La résolution combinée a été simulée sous Windows. Pip peut modifier des dépendances indirectes, dont `python-dateutil`.

### Contrôler les vidéos avec DVC

Avec DVC 3.67.1, les quatre clips historiques ont été vérifiés sur Windows. Après alimentation du cache local, le statut du manifeste était à jour.

```bash
dvc remote list
dvc status data/clips.dvc
```

Le fichier `.dvc/config` ne définit aucun stockage partagé. La restauration depuis Git place les vidéos dans le dossier de travail sans remplir le cache DVC. Si DVC signale uniquement un cache manquant, vérifier les quatre fichiers contre l’historique avant d’alimenter ce cache. Sur un poste où le manifeste et les vidéos sont conformes, `dvc commit data/clips.dvc` enregistre les données dans le cache DVC local. Vérifier ensuite le statut et l’absence de changement du manifeste avec `git diff -- data/clips.dvc`.

Pour le partage, le groupe devra confirmer les droits de diffusion, choisir un stockage autorisé, installer le connecteur DVC adapté, configurer une destination par défaut et réserver les identifiants à la configuration locale. Exemple de syntaxe à adapter sur le poste responsable du stockage, seulement après accord du groupe.

```text
dvc remote add -d equipe <URL_APPROUVEE>
dvc push data/clips.dvc
```

Les autres membres pourront alors utiliser `dvc pull data/clips.dvc` et contrôler le statut. Pour une évolution volontaire du jeu, `dvc add data/clips` met à jour le manifeste. Examiner les changements avant de partager le manifeste et les objets correspondants. Aucun échange avec un stockage distant n’a été testé.

### Archiver les poids avec MLflow

L’archivage local a été contrôlé avec MLflow 3.18.1 et une base SQLite temporaire. La copie relue était identique aux poids d’origine et la fiche contenait leur empreinte. Les essais portaient sur le stockage local uniquement.

Le script [scripts/log_yolo_model.py](scripts/log_yolo_model.py) attend le fichier local `yolo/yolo26n.pt`. Pour forcer un suivi SQLite sur le poste, exécuter depuis la racine dans l’environnement MLOps.

```bash
python scripts/log_yolo_model.py --tracking-uri sqlite:///mlflow.db
```

Le script affiche l’identifiant du run et l’URI de l’artefact. Il conserve les poids d’origine et consigne une copie sous `weights/`, une fiche `model_card.md`, le nom, le format, le SHA-256 et la version d’Ultralytics détectée. Dans l’environnement MLOps seul, cette version vaut `unknown`. L’archivage ne fournit aucune métrique de détection ou de comptage.

Pour consulter les runs locaux, lancer `mlflow ui --backend-store-uri sqlite:///mlflow.db` puis ouvrir <http://127.0.0.1:5000>. La base SQLite et les dossiers locaux `mlruns/` et `mlartifacts/` sont ignorés par Git. Sans argument explicite, le script prend en compte `MLFLOW_TRACKING_URI` avant sa configuration locale par défaut. Vérifier la destination avant utilisation et éviter toute URI contenant des secrets, car le script affiche cette valeur. Aucun serveur partagé n’est nécessaire à la validation locale.

## Méthodologie prévue

1. OpenCV lira le MP4 image par image. YOLO localisera les véhicules, estimera leur classe et filtrera les détections selon un seuil de confiance.
2. ByteTrack associera les détections entre images et fournira un identifiant par piste, en particulier lorsque les détections varient ou sont brièvement masquées.
3. Le module de comptage détectera le franchissement de la ligne dans le sens configuré. Il mémorisera les événements déjà enregistrés pour empêcher le double comptage d’un même franchissement par une piste.
4. L’interface présentera les totaux et la vidéo annotée. Les statistiques agrégées seront exportables en CSV.

La méthode de référence détectera le mouvement avec OpenCV et comptera les franchissements sans classification. Pour l’évaluation, le groupe annotera manuellement les passages, leur classe et leur sens. Il utilisera des vidéos distinctes pour les réglages et les essais finaux, figera la ligne, le seuil de confiance et la configuration du tracker, puis consignera le matériel et les versions utilisées.

## Métriques et critères d’acceptation

Pour chaque vidéo et sens, `erreur absolue = |total calculé − total annoté|`. Lorsque le total annoté est positif, `erreur relative (%) = 100 × erreur absolue / total annoté`. En l’absence de passage annoté, rapporter l’erreur absolue. Rapporter aussi la précision et le rappel des franchissements appariés aux annotations, les erreurs par classe, les doublons et passages manqués séparément, le temps de traitement et les FPS sur la machine de test.

Les objectifs de la [section 5 de l’étude](docs/etude-de-conception.md#5-métriques-baseline-et-critères-dacceptation) restent à vérifier expérimentalement.

| Critère | Cible |
| --- | --- |
| Erreur relative moyenne | Au plus 10 % sur les vidéos de test contenant au moins un passage |
| Erreur relative par vidéo | Au plus 20 % pour les vidéos où cette erreur est définie |
| Répartition | Totaux affichés pour les quatre classes |
| Doublons | Un même franchissement orienté produit un seul événement par piste |
| Utilisation | Importer, traiter et consulter les résultats depuis l’interface |
| Comparaison | Erreur de comptage inférieure à celle de la référence OpenCV sur les mêmes vidéos |

## Limites et confidentialité

Les occultations, la faible lumière, la pluie, les véhicules lointains, la position de la ligne et les pertes ou échanges d’identifiants peuvent dégrader le comptage. Les quatre clips couvrent un échantillon limité de situations routières. Les performances observées devront être interprétées à l’échelle de ce jeu de test.

Les plaques, visages, lieux et horaires visibles peuvent identifier des personnes ou révéler des déplacements. Le traitement est prévu en local. Le groupe limitera la conservation des vidéos brutes et l’accès aux exports. Il privilégiera les statistiques agrégées et floutera les éléments reconnaissables si une diffusion autorisée le nécessite.

## Feuille de route

1. Reproduire l’environnement local, organiser le stockage partagé et documenter les droits sur les vidéos.
2. Développer et contrôler la détection YOLO sur vidéo.
3. Intégrer ByteTrack et le comptage par ligne, puis vérifier les cas de franchissement.
4. Réaliser l’interface Streamlit et l’export CSV.
5. Constituer la vérité terrain, comparer la méthode YOLO à la référence OpenCV et finaliser les tests et la documentation de déploiement.

## Membres du groupe

- Ayoub BELOUANAS
- Youness LAKBAB
- Mohamed NEJJARI
- Oussama BANANI
