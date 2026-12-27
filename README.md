# Comptage de véhicules avec YOLO pré-entraîné

Application universitaire de comptage de voitures, motos, bus et camions dans une vidéo. YOLO26n détecte les véhicules, ByteTrack associe les détections aux pistes et une ligne virtuelle permet de compter les franchissements dans chaque sens.

L’interface Streamlit présente les totaux, les exports CSV, la vidéo annotée et les explications des passages (XAI). Le projet utilise un modèle pré-entraîné, sans fine-tuning.

## Démarrage rapide

Prérequis pour une installation locale: Python 3.12 et Git. Cloner le dépôt, puis ouvrir un terminal à sa racine.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ui.txt
python -m scripts.create_env
python -m streamlit run ui/app.py
```

### Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ui.txt
python -m scripts.create_env
python -m streamlit run ui/app.py
```

Sur macOS, vérifier la disponibilité de la paire PyTorch pour l’architecture du Mac avant l’installation. Sur Windows avec GPU NVIDIA, voir la [configuration CUDA](docs/guide-utilisateur.md#choisir-cpu-ou-gpu).

Ouvrir l’adresse affichée, généralement http://localhost:8501. La commande crée un fichier `.env` local si celui-ci n’existe pas. Utiliser la valeur `PLATFORM_API_KEY` de ce fichier pour se connecter. Ne jamais publier cette clé. Si `.env` existe déjà, conserver sa configuration ou demander la clé à la personne qui gère l’instance.

### Démonstration et analyse réelle

Sans ressources privées, l’application ouvre le mode **Démonstration sans ressources** avec des résultats simulés. Pour lancer une véritable analyse, récupérer auprès de l’équipe les fichiers privés et les placer ici:

- `yolo/yolo26n.pt` — poids de référence, vérifiés par le moteur.
- `data/clips/` — vidéos MP4 locales. Un MP4 peut aussi être importé depuis l’interface.

Les poids et vidéos sont partagés par un canal privé convenu entre les membres. Le manifeste `data/clips.dvc` décrit les vidéos. Aucun stockage distant DVC partagé n’est configuré dans ce dépôt. MLflow peut conserver une copie locale du modèle. Les instructions figurent dans le guide et le script d’archivage.

## Docker

Avec Docker et Compose installés, créer d’abord `.env` avec la commande ci-dessus. Pour une démonstration sans ressources privées:

```bash
docker compose -f docker-compose.demo.yml up --build -d
docker compose -f docker-compose.demo.yml down
```

Pour l’analyse réelle, préparer les poids et les clips aux chemins indiqués, puis lancer:

```bash
docker compose up --build -d
docker compose down
```

L’interface est accessible sur http://localhost:8501. L’image utilise le CPU. Le port est lié à l’interface locale. Pour un déploiement exposé, prévoir une authentification adaptée et HTTPS devant Streamlit.

## MLOps et supervision

Le [guide MLOps](docs/mlops.md) explique comment retrouver une analyse dans Grafana,
reproduire une évaluation avec DVC et récupérer le checkpoint associé dans MLflow.
Pour un premier essai sans vidéos, créer `.env` comme indiqué plus haut. Si ce fichier
existe déjà, y ajouter un mot de passe distinct `GRAFANA_ADMIN_PASSWORD`.

```bash
docker compose -f docker-compose.demo.yml -f docker-compose.mlops.yml up --build -d
```

Dans [Streamlit](http://localhost:8501), cliquer sur **Envoyer une analyse simulée à Grafana**.
Dans [Grafana](http://localhost:3000), ouvrir **Comptage de véhicules** et choisir le mode
`demo`. Le compteur augmente de six passages. Les évaluations envoyées au serveur sont
consultables dans [MLflow](http://localhost:5000).

## Tests et développement

```bash
python -m pip install -r requirements-dev.txt -r requirements-mlops.txt
ruff check .
python -m pytest tests -q
```

Les tests ne nécessitent généralement pas de poids ni de vidéos privées. Les tests utilisant des ressources locales peuvent être ignorés lorsqu’elles sont absentes.

`requirements.txt` contient les dépendances communes, `requirements-ui.txt` celles de l’interface et `requirements-dev.txt` celles des tests. Installer `requirements-mlops.txt` pour utiliser MLflow et DVC.

## Organisation

| Emplacement | Rôle |
| --- | --- |
| `monprojet/` | Détection, suivi, comptage, évaluation et export |
| `ui/` | Interface Streamlit, contrôle d’accès et visualisation XAI |
| `scripts/` | Exemples, évaluation, extraction d’images et gestion locale |
| `data/annotations/` | Annotations de référence |
| `configs/` | Profils de vision |
| `monitoring/` | Prometheus, Tempo et tableau de bord Grafana |
| `dvc.yaml`, `params.yaml` | Évaluation reproductible sur le jeu de développement |
| `tests/` | Tests automatisés |
| `.github/workflows/` | Intégration continue |
| `docs/` | Guides, méthodologie et sources |

Les résultats, environnements virtuels, secrets, poids et vidéos restent locaux. Les dossiers de travaux pratiques et d’exercices sont conservés séparément.

## Documentation

- [Guide utilisateur](docs/guide-utilisateur.md)
- [Sources des données](docs/sources-donnees.md)
- [Contrats entre modules](docs/contrats-interfaces.md)
- [Évaluation du comptage](docs/evaluation.md)
- [Validation frontend](docs/validation-frontend.md)
- [Étude de conception](docs/etude-de-conception.md)
