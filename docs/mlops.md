# Suivre un comptage et reproduire une évaluation

Le projet utilise les poids pré-entraînés de YOLO26n. Deux parcours répondent à deux questions différentes.

```mermaid
flowchart LR
  A[Streamlit] --> B[YOLO26n et ByteTrack]
  B --> C[Franchissements]
  C --> D[Compteurs et durées]
  D -->|/metrics| P[Prometheus]
  A -->|Traces OTLP| T[Tempo]
  P --> G[Grafana]
  T --> G
  V[Clips DVC et annotations Git] --> E[Évaluation hors ligne]
  W[Poids locaux] --> E
  E --> M[MLflow]
  E --> R[metrics.json et rapports]
```

Grafana montre l'activité de l'application. MLflow conserve les expériences lancées explicitement par les scripts. Une analyse Streamlit ne transmet aucune vidéo à MLflow.

## 1. Essayer la supervision sans les fichiers privés

Depuis la racine du dépôt, avec Docker Desktop démarré et Python 3.12 disponible, créer `.env` une seule fois avec `python -m scripts.create_env`. Si une clé existe déjà, la conserver et ajouter une ligne `GRAFANA_ADMIN_PASSWORD=...` avec un mot de passe distinct. Pour en générer un, utiliser `python -c "import secrets; print(secrets.token_hex(24))"`. Le mot de passe configure le compte Grafana à la création du volume.

```bash
docker compose -f docker-compose.demo.yml -f docker-compose.mlops.yml up --build -d
docker compose -f docker-compose.demo.yml -f docker-compose.mlops.yml ps
```

| Service local | Vérification |
| --- | --- |
| [Streamlit](http://localhost:8501) | Se connecter avec `PLATFORM_API_KEY` puis cliquer sur **Envoyer une analyse simulée à Grafana**. Copier l'identifiant de trace. |
| [Prometheus](http://localhost:9090/targets) | La cible `vehicle-counting` doit passer à `UP`. La collecte a lieu toutes les cinq secondes. |
| [Grafana](http://localhost:3000/d/vehicle-counting?var-mode=demo) | Utiliser `admin` et `GRAFANA_ADMIN_PASSWORD`. Dans **Comptage de véhicules**, sélectionner `demo`. |
| [Grafana Explore](http://localhost:3000/explore) | Sélectionner **Tempo**, puis rechercher la trace par son ID après quelques secondes. |
| [MLflow](http://localhost:5000) | L'expérience `vehicle-counting-yolo` apparaît après le premier archivage ou la première évaluation sur le serveur. |

**Vérification rapide** — Chaque clic ajoute six passages simulés, trois dans chaque sens. Changer un filtre ou recharger la page ne doit pas ajouter de passages. Dans Prometheus, exécuter cette requête et comparer avec le tableau de bord.

```promql
sum by (direction) (vehicle_crossings_total{mode="demo"})
```

Les compteurs sont cumulés depuis le démarrage du processus Streamlit. Le panneau des images concerne uniquement les vidéos réellement traitées. La durée moyenne utilise cinq minutes d'historique et peut rester vide avant plusieurs collectes. Le mode `yolo` comptabilise uniquement les franchissements des analyses terminées avec succès. Une erreur de traitement incrémente le compteur d'échecs. La trace indique l'étape en erreur, sans le message brut, le nom du fichier ni les identifiants des pistes.

Pour passer aux vidéos réelles, arrêter la démonstration puis utiliser la configuration qui monte les fichiers privés en lecture seule.

```bash
docker compose -f docker-compose.demo.yml -f docker-compose.mlops.yml down
docker compose -f docker-compose.yml -f docker-compose.mlops.yml up --build -d
```

La commande `down` avec les mêmes fichiers arrête la pile. Les volumes de MLflow, Grafana et Prometheus persistent. Les traces de Tempo sont temporaires, limitées à 24 heures et perdues à l'arrêt du conteneur. Les ports publiés sont liés à la boucle locale. Les ports internes 9100, 4318 et 3200 restent sur le réseau Compose.

## 2. Capturer le modèle

Activer l'environnement Python du [README](../README.md), puis installer les outils et lancer les vérifications locales.

```bash
python -m pip install -r requirements-dev.txt -r requirements-mlops.txt
ruff check .
python -m pytest tests -q
dvc stage list
```

Pour suivre les expériences dans le serveur Docker, définir l'URI **dans le terminal qui exécutera les scripts et DVC**. Sans cette variable, les scripts utilisent la base SQLite locale `mlflow.db` à la racine du dépôt.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
```

Sous Linux ou macOS, utiliser `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000`.

Placer les poids de l'équipe dans `yolo/yolo26n.pt` puis lancer l'archivage seul.

```bash
python -m scripts.log_yolo_model
```

Dans l'expérience `vehicle-counting-yolo`, ouvrir le run et le modèle associé. Le paquet contient le checkpoint natif, `tracker.json` et `requirements.txt`. Le run conserve l'empreinte SHA-256 et la version d'Ultralytics. Cet archivage ne lance ni entraînement ni inférence. Le statut `READY` confirme la fin de la copie. Le moteur continue à vérifier l'empreinte de référence lors du chargement.

Pour récupérer une copie dans un dossier séparé, remplacer `RUN_ID` par l'identifiant du run YOLO.

```python
from pathlib import Path

import mlflow
from scripts.log_yolo_model import sha256_file, tracking_uri

mlflow.set_tracking_uri(tracking_uri())
client = mlflow.MlflowClient()
run = client.get_run("RUN_ID")
model = client.get_logged_model(run.data.tags["checkpoint_model_id"])
target = Path("results/restored")
target.mkdir(parents=True, exist_ok=True)
folder = Path(mlflow.artifacts.download_artifacts(
    artifact_uri=model.artifact_location, dst_path=str(target)
))
weights = folder / run.data.params["checkpoint_filename"]
assert sha256_file(weights) == run.data.params["checkpoint_sha256"]
print(weights)
```

## 3. Reproduire les mesures

Le manifeste `data/clips.dvc` décrit les quatre clips privés. Aucun stockage partagé n'est fourni. Récupérer les fichiers auprès de l'équipe et les placer dans `data/clips/`. Si l'équipe dispose déjà d'un stockage DVC alimenté, configurer son emplacement localement.

```bash
dvc remote add --local -d equipe CHEMIN_DU_STOCKAGE
dvc pull data/clips.dvc
```

En cas de remise manuelle des fichiers, contrôler `dvc status data/clips.dvc`. Si seuls les objets du cache manquent, utiliser `dvc commit data/clips.dvc` puis vérifier que le manifeste Git reste inchangé. Conserver les clés du stockage hors de Git. Le checkpoint reste une dépendance locale dont DVC calcule l'empreinte et que MLflow archive.

```bash
dvc repro evaluate
dvc metrics show
dvc status
```

La phase `evaluate` compare YOLO et la baseline OpenCV sur le jeu `dev`. Elle inclut explicitement les annotations provisoires, car les quatre fichiers du dépôt portent actuellement la mention `draft`. Un brouillon sans événements annotés peut fausser les scores. Utiliser ces résultats pour tester le parcours. Pour une évaluation finale, faire relire les annotations selon le [protocole](../data/annotations/README.md) puis lancer `python -m scripts.evaluate_counting --split test --mlflow`, sans `--include-draft`.

| Sortie | Utilisation |
| --- | --- |
| `params.yaml` | Régler la confiance du détecteur et la tolérance en images. |
| `dvc.lock`, `metrics.json` | Examiner et versionner ces fichiers après une exécution sur les vraies données. |
| `results/dvc/report.md` | Comparer les erreurs de comptage, la précision et le rappel. |
| `results/dvc/mlflow_run_id.txt` | Retrouver le run, le modèle, les paramètres, les versions et les empreintes des clips. |

Une seconde exécution sans changement réutilise le résultat DVC. Pour créer un nouveau run, par exemple après un changement de serveur MLflow, utiliser `dvc repro --force evaluate`. Pour comparer deux réglages, modifier `confidence`, relancer l'évaluation et comparer les deux runs sur les mêmes clips. Le nombre de passages seul ne permet pas de conclure à une amélioration.

## Dépannage

- **Cible indisponible** — Vérifier que les deux fichiers Compose ont servi au démarrage et que le service `platform` est actif. La commande `python -m streamlit run ui/app.py` lance l'interface seule.
- **Aucune trace** — Attendre le démarrage de Tempo et l'envoi du lot de traces. Chercher dans Explore avec `{ resource.service.name = "vehicle-counting" }`.
- **Run absent du serveur** — Contrôler `MLFLOW_TRACKING_URI` dans le terminal d'évaluation et vérifier si DVC a réutilisé un résultat.
- **Dépendance DVC absente** — Vérifier les chemins des clips et des poids. Le mode démonstration fonctionne sans ces fichiers.
