# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** …  ·  **Membres :** Ayoub BELOUANAS  ·  **Date :** 30/11/2026

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP7.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).

---

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

-> Dans le dossier .github

Dernière ligne de `python -m pytest` après la mise en place :

```
8 failed, 42 passed, 4 warnings in 31.94s
```

## 2. Sprint 1 : le fichier ci.yml

Votre fichier `ci.yml` (les deux jobs) :

```yaml
test:
    runs-on: ubuntu-latest             # une machine Linux neuve, prêtée par GitHub
    steps:
      - uses: actions/checkout@v5      # 1. récupérer le code du commit
      - uses: actions/setup-python@v6  # 2. installer Python, comme sur nos PC
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: TP7/requirements.txt
      # TODO sprint 1 : une ligne « - run: ... » par commande, dans cet ordre
      - run: pip install -r requirements.txt
      - run: pip install -e .
      - run: ruff check maintai tests ui
      - run: python -m maintai.dataset
      - run: python -m maintai.train
      - run: python -m pytest
      
      - uses: actions/upload-artifact@v6       # 7. le modèle produit, téléchargeable depuis la page du run
        with:
          name: maintai-modele
          path: |
            TP7/models/
            TP7/data/sensors.csv


image:
    # TODO sprint 1 : ce job ne doit démarrer que si le job test est vert (needs)
    needs: test
    runs-on: ubuntu-latest
    # TODO sprint 1 : permissions : lire le code (contents), écrire les paquets (packages)
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v5
      - run: docker build -t maintai:ci .
      - name: Publier l'image (tags v* seulement)
        # TODO sprint 1 : seulement pour un tag v* (condition if: sur github.ref)
        if: startsWith(github.ref, 'refs/tags/v')
        run: |
          IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/maintai:${GITHUB_REF_NAME}
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          docker tag maintai:ci "$IMAGE"
          docker push "$IMAGE"
          echo "Image publiée : $IMAGE"
```

Le premier run de la pull request :

| Question | Réponse |
|---|---|
| lien du run (onglet Actions) | https://github.com/ayoubbelouanas/maintai/actions/runs/46403295246/job/141795027933#step:9:161 |
| durée | 1m29s |
| étape en échec | Run python -m pytest |
| étapes et job « skipped » | Run actions/upload-artifact@v6 Post Run actions/setup-python@v6|
| tests en échec (journal de l'étape rouge) | test_monitoring.py |

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

-> Aucun nouveau run du workflow n’apparaît dans l’onglet Actions. GitHub ne recherche les workflows que dans .github/workflows/ à la racine du dépôt ; placé dans TP/TP7/.github/workflows/, ci.yml est ignoré.

Pourquoi ne faut-il pas fusionner une pull request rouge ?

-> Une pull request rouge signifie qu’au moins une vérification automatique a échoué. La fusionner intégrerait donc dans main un changement qui n’a pas passé les contrôles, avec un risque de casser l’application ou la livraison ; il faut corriger l’échec et attendre que la CI soit verte avant de fusionner.

## 3. Sprint 2 : surveiller

Trois lignes de `docker compose logs api` :

```
(.venv) (base) sm@MacBookPro TP7 % docker compose logs api
api-1  | INFO:     Started server process [1]
api-1  | INFO:     Waiting for application startup.
api-1  | INFO:     Application startup complete.
api-1  | INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Réponse de `GET /stats` après vos essais :

```
{"requests":0,"errors":0,"mean_latency_ms":0.0,"by_status":{}}
```

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` (variable, écart) | Code de sortie |
|---|---|---|---|
| normaux | `simulate --key ...` | temperature_c    écart  0.02 ok vibration_mm_s   écart  0.06 ok load_pct         écart  0.02 ok runtime_hours    écart  0.12 ok | Pas de dérive. |
| puis plus chauds | `simulate --key ... --hotter 15 --seed 2` | temperature_c    écart  0.50 DÉRIVE vibration_mm_s   écart  0.04 ok load_pct         écart  0.03 ok runtime_hours    écart  0.13 ok | Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin. |

Le run de la pull request après le sprint 2 : lien, durée, résultat.

-> https://github.com/ayoubbelouanas/maintai/actions/runs/46415777370/job/141837971006 

Durée : 1m 41s 

Résultat : Tout les test passent

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```
ghcr.io/ayoubbelouanas/maintai:v0.5.0
```

Sur le PC de déploiement (prénom du membre : …), sortie de `docker compose ps` :

```
NAME           IMAGE                                   COMMAND                  SERVICE   CREATED              STATUS              PORTS
deploy-api-1   ghcr.io/ayoubbelouanas/maintai:v0.5.0   "uvicorn maintai.api…"   api       About a minute ago   Up About a minute   0.0.0.0:8000->8000/tcp
deploy-ui-1    ghcr.io/ayoubbelouanas/maintai:v0.5.0   "python -m streamlit…"   ui        About a minute ago   Up About a minute   8000/tcp, 0.0.0.0:8501->8501/tcp
```

| Essai, depuis un **autre** PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | `http://192.168.1.2:8000/health` | {"status":"ok","model_loaded":true} |
| l'interface Streamlit | `http://192.168.1.2:8501` | Interface Graphique |
| `simulate --url ... --hotter 15` | `http://192.168.1.2:8000` | 50 relevés envoyés à http://192.168.1.2:8000 : 16 alertes |

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```
50 relevés reçus, comparés à 5000 relevés d'entraînement
  temperature_c    écart  1.48   DÉRIVE
  vibration_mm_s   écart  0.06   ok
  load_pct         écart  0.02   ok
  runtime_hours    écart  0.12   ok
Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin.
```

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

-> Au déploiement, les 50 relevés du journal sont tous plus chauds que les données d’entraînement : l’écart mesuré pour temperature_c est donc de 1,48 écart-type. Au sprint 2, les relevés chauds étaient mélangés à des relevés normaux précédemment envoyés, ce qui réduisait l’écart moyen observé.

Mise à jour puis retour arrière :

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| version 1 | ghcr.io/ayoubbelouanas/maintai:v0.5.0 | 0.5.0 | 21s |
| version 2 | ghcr.io/ayoubbelouanas/maintai:v0.5.1 | 0.5.1 | 75.2s |
| retour arrière | ghcr.io/ayoubbelouanas/maintai:v0.5.0 | 0.5.0 | 3s |

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

-> Le PC de déploiement a besoin de Docker, du fichier compose.yaml, du fichier .env, du modèle et des données. Il n’a besoin ni de Python ni du code source MaintAI : l’image publiée sur GHCR fournit le code et les dépendances.

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

Une page au plus. Complétez le tableau avec la démonstration et vos lectures.

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | PC local, runners GitHub Actions, PC de déploiement Docker | Cluster Kubernetes local ou cloud | Espace de travail et ressources Azure |
| Ce qu'il faut installer ou payer | Outils libres ; coût du matériel, du stockage et des quotas utilisés | Logiciel libre, mais cluster Kubernetes et temps d’administration nécessaires | Abonnement Azure ; calcul, stockage, réseau et endpoints sont facturés |
| Suivi des expériences | MLflow suit les runs ; DVC suit les versions des données | Runs, expériences et artefacts suivis par Kubeflow Pipelines | Suivi compatible MLflow dans l’espace de travail |
| Pipeline d'entraînement planifié | Pas de réentraînement planifié dans notre chaîne actuelle | Exécutions récurrentes de pipelines | Pipelines Azure ML planifiables |
| Mise en service du modèle | Image GHCR, lancée manuellement avec Docker Compose | Service comme KServe sur Kubernetes | Endpoints gérés en ligne ou par lots |
| Surveillance | /health, /stats, logs et détection de dérive développés dans MaintAI | Métriques Kubernetes/KServe ; composants de surveillance à configurer | Azure Monitor, journaux et outils de surveillance Azure ML |
| Quand ça vaut la complexité | Petit projet, démonstration, besoins simples | Équipe à l’aise avec Kubernetes ayant besoin de contrôle et de portabilité | Organisation déjà sur Azure voulant des services gérés et une intégration cloud |

Pour MaintAI aujourd'hui, que recommandez-vous, et à partir de quand changeriez-vous d'avis ?

-> pour MaintAI aujourd’hui, nous recommandons la chaîne actuelle, car elle répond au besoin de tester, tracer, publier et déployer le modèle sans administrer un cluster Kubernetes ni maintenir des ressources cloud en continu. Nous réévaluerions ce choix si plusieurs équipes ou services devaient gérer des entraînements planifiés, des déploiements à grande échelle, des règles de gouvernance et une surveillance centralisée.

## 6. Décision : l'ADR 006

Dans `docs/adr/006-deploiement.md` : comment l'image et le modèle arrivent sur le PC de déploiement, et comment revenir en arrière. Résumez en deux phrases :

-> L’image versionnée est publiée sur GHCR par GitHub Actions, tandis que le modèle et les données sont téléchargés comme artefact et placés à côté de compose.yaml sur le PC de déploiement. Pour changer de version ou revenir en arrière, nous modifions MAINTAI_IMAGE dans .env puis relançons Docker Compose ; cette solution est simple, mais demande de gérer Docker, les fichiers de déploiement et les ressources du PC.

## 7. Questions de compréhension

1. Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?

   -> L’intégration continue vérifie le style, exécute les tests, entraîne le modèle et construit l’image dans un environnement automatisé. Elle ne garantit pas à elle seule que le service fonctionnera sur le réseau réel du PC de déploiement, ni que les prédictions seront exactes sur les données réelles.

2. Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?

   -> L’image est publiée uniquement pour un tag v* afin de publier une version identifiée et testée, plutôt que chaque changement intermédiaire. Les tags permettent aussi de retrouver et de redéployer une version précise.

3. Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?

   -> Le mot de passe n’est pas écrit dans ci.yml : GitHub Actions fournit le secret temporaire GITHUB_TOKEN à l’exécution du workflow. Le job reçoit l’autorisation packages: write pour publier sur GHCR.

4. `/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?

   -> Le troisième niveau, la surveillance du modèle, peut détecter que la distribution des relevés s’éloigne des données d’entraînement. Cela peut révéler un risque pour les prédictions, mais ne prouve pas à lui seul qu’elles sont fausses : pour mesurer leur exactitude, il faut connaître les résultats réels des pannes.

## 8. Le rendu Git

- Lien de la pull request : …
- La CI est verte sur la pull request : oui / non
- Le tag `tp7` existe sur GitHub : oui / non
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? oui / non

## 9. Ce qui reste flou

…
