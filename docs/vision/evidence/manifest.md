# Manifeste de validation · 14 décembre 2026

Le code testé correspond aux fichiers locaux de `feature/ai-vision` sur la base `a44c1da`. Cet identifiant désigne la base de stabilisation, pas un commit contenant la livraison. [Synthèse des résultats](../experimental-results.md) · [Guide de reproduction](../README.md)

## Contenu partageable

| Fichier | Origine et usage |
|---|---|
| [benchmarks.csv](benchmarks.csv) | Projection vérifiée des 19 bilans historiques, limitée à des colonnes techniques. Six décimales au maximum. Aucun chemin source absolu. |
| [validation.json](validation.json) | Environnement, empreintes SHA-256 des ressources, paramètres effectifs des deux profils, bilan des tests, contrôles courts et métadonnées du MP4. |
| [Protocole et relecture](../optimization.md) | Détail des paramètres, votes, buffers, interruptions et commandes des lots complets. |

SHA-256 des deux fichiers texte après normalisation des fins de ligne en LF, encodage UTF-8.

```text
benchmarks.csv 6e1fa4f9fe6b927c4fed9ee742582efa73e1f999d8756791399597bf7f8a57b6
validation.json 567cb1098db98688a554db0a79d02e59418bd22c3082c026df50d2ad665a1639
```

Les ressources restent sur le poste d’origine. Le MP4 `results/vision_final_demo_ids.mp4` a été relu sans réencodage, 200 images décodées en 1280 × 720 à 25 FPS, soit 8 s. Les poids, clips, captures, sorties brutes, comptes locaux et chemins personnels sont exclus de ce dossier. Les empreintes identifient les fichiers et ne prouvent aucun droit de redistribution.

## Lire le CSV

La paire `lot` et `trial` repère le fichier `results/benchmarks/<lot>/trial-NNN.json`. `clip` est le préfixe numérique du nom source. Tous les extraits historiques démarrent à zéro. Les quatre lots sont `grid` (8 essais), `sizes` (6), `validation` (4) et `complete` (1). Les lignes du premier lot gardent le champ `threads` vide, car sa valeur effective après chargement n’a pas été enregistrée.

- `yolo` et `tracked` sont des nombres d’observations, `weak` le sous-ensemble suivi sous le seuil haut. `ids` est local à un essai. `short` désigne les pistes publiées une à trois fois.
- `gaps` compte les interruptions suivies d’un retour, `missing` les images absentes cumulées et `changes` les changements de classe d’un même ID. `small` compte les boîtes détectées d’aire inférieure à 1 024 pixels².
- `mean_ms`, `p50_ms` et `p95_ms` mesurent l’inférence. Les champs en `_s` sont en secondes. `processing_fps` utilise `elapsed_s` hors chargement et chauffe. `rss_peak_mib` est le maximum échantillonné du processus.

## Contrôles et reproduction

Les bilans JSON et CSV ont été rapprochés champ par champ. Les 14 traces historiques disponibles ont permis de recalculer les observations, les longueurs et les interruptions. Les cinq essais prolongés sont documentés par leurs bilans et leurs relevés mémoire, sans trace par image. Le nouveau contrôle de deux fois huit images reste séparé.

```powershell
$py = '.\.venv-validation\Scripts\python.exe'
$clip = 'data/clips/19310840-hd_1280_720_25fps.mp4'
& $py -B -m pip check
& $py -B -m scripts.demo_detection --image yolo/bus.jpg
& $py -B -m scripts.demo_video --video $clip --max-frames 5
& $py -B -m scripts.demo_tracking --video $clip --max-frames 12
& $py -B -m scripts.demo_vision_integration --config configs/vision_cpu.toml --video $clip --max-frames 12
& $py -B -m scripts.demo_vision_integration --config configs/vision_cpu_fast.toml --video $clip --max-frames 12
& $py -B -m scripts.benchmark_vision $clip --max-frames 8 --threads 4 --trace --image-size 480 640
& $py -B -m pytest tests/test_config.py tests/test_contracts.py tests/test_detector.py tests/test_pipeline.py tests/test_tracker.py tests/test_benchmark.py -v -p no:cacheprovider
```

Sur un autre poste, adapter `$py` selon le [guide](../README.md). Comparer les paramètres et les volumes avant les temps. Les scripts de mesure créent un nouveau dossier. La lecture complète des 19 essais n’est pas nécessaire pour ce contrôle court.

**Résultat de la suite complète.** 283 tests réussis en 33,57 s, sans échec ni test ignoré. Dans une copie temporaire séparée sans vidéos ni poids, le test d’export simulé réussit et le test réel signale la ressource absente. Ce contrôle ciblé n’est pas une installation sur un poste neuf.

## Vérification indépendante des deux fichiers

Depuis la racine, avec l’environnement Python du projet, le bloc suivant recalcule les empreintes et les totaux.

```python
import csv
import hashlib
import json
from pathlib import Path

root = Path("docs/vision/evidence")
for name in ("benchmarks.csv", "validation.json"):
    data = (root / name).read_text(encoding="utf-8").encode("utf-8")
    print(name, hashlib.sha256(data).hexdigest())
with (root / "benchmarks.csv").open(encoding="utf-8", newline="") as source:
    trials = list(csv.DictReader(source))
record = json.loads((root / "validation.json").read_text(encoding="utf-8"))
assert len(trials) == record["benchmark"]["trials"] == 19
assert sum(int(t["frames"]) for t in trials) == record["benchmark"]["frames"] == 5016
assert sum(record["tests"]["files"].values()) == record["tests"]["passed"] == 283
```
