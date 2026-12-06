# Comptage de véhicules avec YOLO pré-entraîné

Projet du module **Développement et déploiement d'applications intelligentes**.
Le prototype utilisera YOLO pré-entraîné pour détecter les véhicules, un tracker
pour conserver leurs identifiants, puis une ligne virtuelle pour compter les
passages. Aucun réentraînement n'est prévu pour la première version.

## Environnement

```bash
python -m venv .venv
source .venv/bin/activate       # macOS / Linux
# Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Enregistrer les poids YOLO dans MLflow

Les poids pré-entraînés du dépôt (`yolo/yolo26n.pt`) sont enregistrés comme
artefact d'un run MLflow. Le script consigne le nom et le format du modèle, son
empreinte SHA-256 et la version d'Ultralytics installée. Le fichier original
reste dans `yolo/`; MLflow garde une copie versionnée dans le run.

```bash
python scripts/log_yolo_model.py
```

Par défaut, les métadonnées de suivi sont stockées dans la base SQLite locale
`mlflow.db` et les artefacts sous `mlruns/`. Pour consulter les runs :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Puis ouvrir <http://127.0.0.1:5000>. L'URI du run et son identifiant sont aussi
affichés par le script. Pour utiliser un serveur MLflow partagé, définir
`MLFLOW_TRACKING_URI` avant de lancer le script, par exemple :

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python scripts/log_yolo_model.py
```

## Données suivies avec DVC

Les quatre vidéos de démonstration sont suivies par DVC via
[`data/clips.dvc`](data/clips.dvc). Les fichiers restent dans `data/clips/` en
local et dans le cache DVC ; Git conserve le fichier `.dvc` qui décrit le jeu
de données. Après configuration du stockage DVC partagé par l'équipe, récupérer
les vidéos avec :

```bash
dvc pull data/clips.dvc
```

Après ajout ou remplacement d'une vidéo, mettre à jour le suivi avec
`dvc add data/clips`, puis envoyer les nouveaux objets au stockage distant avec
`dvc push data/clips.dvc`.

## État du prototype

L'intégration MLflow des poids est la première étape. Le pipeline vidéo,
tracking, comptage, interface, évaluation et déploiement restent à construire.
Voir [`docs/etude-de-conception.md`](docs/etude-de-conception.md) pour le
périmètre, les métriques proposées et les limites prévues.
