# Guide utilisateur · Vehicle Counting

## Préparer le poste

Depuis la racine du dépôt, préparer Python 3.12 et installer les dépendances
selon les instructions PyTorch du README pour votre système. Installer ensuite
les dépendances de l’interface avec `python -m pip install -r requirements-ui.txt`.

Récupérer les ressources privées auprès de l’équipe. Les poids doivent être
placés dans `yolo/yolo26n.pt` et les vidéos locales dans `data/clips/`.
Le moteur vérifie l’empreinte du checkpoint de référence. Les vidéos ne sont
pas stockées dans Git.

## Accès à la plateforme

L’interface exige une clé partagée `PLATFORM_API_KEY`. Elle est lue côté
serveur depuis l’environnement ou le fichier local `.env`. Sans clé valide,
l’interface refuse l’accès. Le fichier `.env.example` est un modèle sans
secret. Pour créer une clé locale si aucun fichier `.env` n’existe :

```bash
python -m scripts.create_env
```

Ouvrir `.env` localement pour récupérer la clé et la transmettre uniquement
par un canal privé aux personnes autorisées. La saisir sur la page de
connexion. Ne jamais ajouter `.env` à Git. Une rotation de la clé invalide
les sessions utilisant l’ancienne valeur.

Le mode démonstration affiche des résultats simulés sans modèle ni vidéo privée.
Pour une analyse réelle, sélectionner le mode Analyse réelle et fournir un MP4.

## Démarrer avec Docker

Installer Docker avec Compose, préparer `.env`, `yolo/yolo26n.pt` et
`data/clips/` sur le poste. Depuis la racine :

```bash
docker compose up --build -d
docker compose ps
```

Ouvrir `http://localhost:8501`. Les poids et clips sont montés en lecture
seule. Les fichiers temporaires utilisent le conteneur et les résultats
persistants éventuels utilisent le volume `platform-results`. Pour arrêter :

```bash
docker compose down
```

Pour tester uniquement la démonstration sans ressources privées :

```bash
docker compose -f docker-compose.demo.yml up --build -d
docker compose -f docker-compose.demo.yml down
```

L’image utilise le CPU. L’accès réseau est limité à l’interface locale du
poste. Le formulaire contrôle les actions de l’application Streamlit avec
une clé partagée. Pour une exposition sur Internet, prévoir un proxy HTTPS
avec authentification, limitation des tentatives et contrôle d’accès aux
ressources Streamlit. La clé seule ne fournit pas de comptes individuels,
de journal d’audit ni d’authentification HTTP des routes internes.

## Lancer l’interface

```bash
python -m streamlit run ui/app.py
```

Ouvrir l’adresse locale affichée par Streamlit, généralement
`http://localhost:8501`.

## Choisir CPU ou GPU

Le choix **Automatique** utilise le premier GPU CUDA reconnu par PyTorch,
ou le CPU si aucun GPU n’est disponible. Le choix **CPU** force le calcul
sur le processeur. **GPU NVIDIA** apparaît lorsque CUDA est disponible.
Les profils Référence et Rapide règlent la taille d’entrée du modèle.

Sur Windows, créer un environnement séparé et installer une version CUDA
de PyTorch compatible avec le pilote NVIDIA. Exemple PowerShell depuis
la racine du dépôt, après installation de Python 3.12 et du pilote :

```powershell
nvidia-smi
py -3.12 -m venv .venv-cuda
.\.venv-cuda\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-ui.txt
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
python -m streamlit run ui/app.py
```

La version CUDA 12.6 est un exemple proposé par PyTorch pour cette paire.
Vérifier les options et les exigences du pilote dans les
[instructions officielles PyTorch](https://pytorch.org/get-started/previous-versions/#v2121).
La disponibilité et les performances sur la RTX 3080 restent à vérifier sur
le poste Windows. En cas d’erreur GPU, sélectionner CPU et vérifier le pilote
et la version CUDA de PyTorch.

## Compter les passages

1. Choisir une vidéo locale ou importer un MP4. La limite d’import par défaut
   est de 200 Mo et peut être ajustée dans `.streamlit/config.toml`.
2. Vérifier la résolution et l’aperçu de la première image.
3. Choisir le périphérique, le profil de résolution, le seuil, les catégories et les sens à compter dans
   la barre latérale.
4. Placer les deux extrémités de la ligne à l’aide des curseurs. Le point vert
   désigne le début et le rouge la fin. Le sens 1 correspond au passage du côté
   négatif vers le côté positif de cette ligne orientée.
5. Lancer le traitement et suivre la progression. Le traitement CPU peut
   prendre plusieurs minutes.
6. Consulter les passages par catégorie et par sens. Télécharger le CSV ou
   la vidéo annotée. L’interface privilégie H.264 si OpenCV le permet.
   Sinon, elle essaie FFmpeg et conserve le MP4 original si la conversion échoue.

Les résultats sont conservés dans la session du navigateur jusqu’à un
changement de configuration ou un nouveau traitement. Les fichiers temporaires
sont supprimés à la fin du traitement. Les résultats de session occupent de
la mémoire, ce qui convient surtout aux clips de démonstration.

## En cas d’erreur

- Vérifier les poids locaux et leur empreinte auprès de P1.
- Vérifier que le MP4 est lisible et que l’espace disque est suffisant.
- Vérifier l’installation de PyTorch et d’Ultralytics dans le même environnement
  Python que Streamlit.
- Si la lecture web échoue, installer les dépendances de `requirements-ui.txt`
  et télécharger le MP4 pour vérifier son contenu.
- Les totaux représentent des franchissements de ligne. Le résultat dépend
  du placement de la ligne et de la qualité du suivi.

## Explications XAI

Cocher **Conserver les explications XAI** avant le traitement. Pour chaque
passage émis, la section XAI affiche l’identifiant, la catégorie retenue, le
sens, l’image et les positions de référence de part et d’autre de la ligne.
La distance signée décrit le côté de la ligne. Le score affiché correspond
à l’observation courante et ne garantit pas la justesse du modèle.

Les vingt premières preuves visuelles au maximum sont conservées en mémoire.
Les explications textuelles de tous les passages peuvent être téléchargées
en JSON. Les captures contiennent des images de la vidéo et doivent être
partagées selon les droits applicables. Cette fonction explique les décisions
de comptage et les observations associées. Elle ne calcule pas de carte
d’activation interne de YOLO.
