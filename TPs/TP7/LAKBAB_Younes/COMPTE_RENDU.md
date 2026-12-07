# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** …  ·  **Membres :** …  ·  **Date :** …

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP7.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).

---

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

.github/workflows/ci.yml

Dernière ligne de `python -m pytest` après la mise en place :

```
8 failed, 42 passed, 4 warnings in 94.31s (0:01:34)
```

## 2. Sprint 1 : le fichier ci.yml

Votre fichier `ci.yml` (les deux jobs) :

```yaml
jobs:
  test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v5

      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: requirements.txt

      - run: pip install -r requirements.txt

      - run: pip install -e .

      - run: ruff check maintai tests ui

      - run: python -m maintai.dataset

      - run: python -m maintai.train

      - run: python -m pytest

      - uses: actions/upload-artifact@v6
        with:
          name: maintai-modele
          path: |
            models/
            data/sensors.csv

  image:
    needs: test
    runs-on: ubuntu-latest

    permissions:
      contents: read
      packages: write

    steps:
      - uses: actions/checkout@v5

      - run: docker build -t maintai:ci .

      - name: Publier l'image (tags v* seulement)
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
| lien du run (onglet Actions) | https://github.com/youneslakbab9-lab/MaintAI-TP7/actions |
| durée | 1 minute et 8 secondes |
| étape en échec | Run python -m pytest |
| étapes et job « skipped » |L'étape de sauvegarde de l'artefact maintai-modele et le job image doivent être ignorés après l'échec des tests. Le job image dépend du job test grâce à l'instruction needs: test.  |
| tests en échec (journal de l'étape rouge) | Les tests locaux identifient cinq échecs dans tests/test_monitoring.py, concernant la journalisation des requêtes, les statistiques, l'enregistrement des prédictions et la détection de dérive. |

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

L'onglet Actions ne montre aucune exécution de ce workflow, car GitHub Actions recherche les fichiers de workflow uniquement dans le dossier .github/workflows/ situé à la racine du dépôt.

Pourquoi ne faut-il pas fusionner une pull request rouge ?

Une pull request rouge indique qu'une étape de l'intégration continue a échoué. La fusion risque donc d'introduire du code défectueux dans la branche principale main. Il faut corriger les erreurs et obtenir un pipeline vert avant de fusionner.

## 3. Sprint 2 : surveiller

Trois lignes de `docker compose logs api` :

```
2026-11-30 10:40:27,331 INFO POST /v1/predict 200 55.2 ms
2026-11-30 10:40:27,444 INFO POST /v1/predict 200 108.7 ms
2026-11-30 10:41:07,352 INFO GET /stats 200 1.6 ms
```

Réponse de `GET /stats` après vos essais :

```
{"requests":107,"errors":0,"mean_latency_ms":59.9,"by_status":{"200":105,"401":1,"404":1}}
```

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` (variable, écart) | Code de sortie |
|---|---|---|---|
| normaux | `simulate --key ...` |temperature_c : 0.01, vibration_mm_s : 0.03, load_pct : 0.04, runtime_hours : 0.10. Pas de dérive. | 0 |
| puis plus chauds | `simulate --key ... --hotter 15 --seed 2` |temperature_c : 0.77 (DÉRIVE), vibration_mm_s : 0.01, load_pct : 0.05, runtime_hours : 0.12. | 1 |

Le run de la pull request après le sprint 2 : lien, durée, résultat.

Lien : https://github.com/youneslakbab9-lab/MaintAI-TP7/actions

Run : TP7 #2.

Durée totale : 2 min 22 s.

Job test : 1 min 25 s.

Job image : 52 s.

Résultat : Success.

Artefact généré : maintai-modele (45,5 Ko).

Tests locaux : 50 passed, 4 warnings in 65.31s.

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```
ghcr.io/youneslakbab9-lab/maintai:v0.5.0
```

Sur le PC de déploiement (prénom du membre : Younes), sortie de `docker compose ps` :

```
NAME                 IMAGE                                      SERVICE   STATUS         PORTS
maintai-prod-api-1   ghcr.io/youneslakbab9-lab/maintai:v0.5.0   api       Up 6 minutes   0.0.0.0:8000->8000/tcp
maintai-prod-ui-1    ghcr.io/youneslakbab9-lab/maintai:v0.5.0   ui        Up 6 minutes   0.0.0.0:8501->8501/tcp
```

| Essai, depuis un **autre** PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | `http://<IP>:8000/health` | À vérifier depuis un autre PC. En local : `{"status":"ok","model_loaded":true}` |
| l'interface Streamlit | `http://<IP>:8501` | Conteneur actif. Accès distant à vérifier. |
| `simulate --url ... --hotter 15` | `http://<IP>:8000` | Test local réussi : 50 relevés envoyés, 16 alertes. Test distant à effectuer. |

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```
50 relevés reçus, comparés à 5000 relevés d'entraînement
  temperature_c    écart  1.48   DÉRIVE
  vibration_mm_s   écart  0.06   ok
  load_pct         écart  0.02   ok
  runtime_hours    écart  0.12   ok
Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin.
```

Code de sortie : `1`.

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

Au sprint 2, le journal contenait 51 relevés précédents et 50 relevés chauds. Le mélange des données réduisait l'écart moyen de température, qui était de 0,77. Lors du déploiement, le journal était initialement vide et ne contenait que les 50 relevés chauds. La dérive est donc plus importante, avec un écart de 1,48. Dans les deux cas, le seuil de 0,5 est dépassé.

Mise à jour puis retour arrière :

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| version 1 | `ghcr.io/youneslakbab9-lab/maintai:v0.5.0` | 0.5.0 (confirmée dans le conteneur) | Non chronométrée |
| version 2 | `ghcr.io/youneslakbab9-lab/maintai:v0.5.1` | 0.5.1 (à vérifier) | À mesurer |
| retour arrière | `ghcr.io/youneslakbab9-lab/maintai:v0.5.0` | 0.5.0 (à vérifier) | À mesurer |

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

Le PC de déploiement doit disposer de :

- Docker et Docker Compose.
- Une connexion au registre GHCR pour télécharger les images.
- Le fichier `compose.yaml`.
- Le fichier `.env` contenant la référence de l'image et les variables de configuration.
- Le dossier `models/` contenant le modèle entraîné et ses métadonnées.
- Le dossier `data/` contenant les données de référence.
- Le dossier `logs/` pour conserver les journaux de prédiction.

Il n'est pas nécessaire d'avoir le code source, le Dockerfile, Git, un environnement virtuel Python, les fichiers de tests ou les dépendances Python installées directement sur le PC.

L'application et ses dépendances sont déjà intégrées dans l'image Docker publiée sur GHCR. Le modèle et les données sont fournis séparément par l'artefact généré par GitHub Actions. Cette séparation facilite le déploiement, la mise à jour et le retour à une version précédente.

## 6. Décision : l'ADR 006

Dans `docs/adr/006-deploiement.md` : comment l'image et le modèle arrivent sur le PC de déploiement, et comment revenir en arrière. Résumez en deux phrases :

…

## 7. Questions de compréhension

1. Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?
   …
2. Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?
   …
3. Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?
   …
4. `/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?
   …

## 8. Le rendu Git

- Lien de la pull request : …
- La CI est verte sur la pull request : oui / non
- Le tag `tp7` existe sur GitHub : oui / non
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? oui / non

## 9. Ce qui reste flou

…
