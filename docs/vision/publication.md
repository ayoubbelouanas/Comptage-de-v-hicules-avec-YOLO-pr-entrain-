# Préparer la publication de la branche vision

**Document de préparation uniquement.** Aucune commande de publication n’a été exécutée pour cette livraison. Attendre l’autorisation explicite avant toute indexation, création de commit, publication ou ouverture de Pull Request. Les autres branches, le stash et le travail collectif restent indépendants.

## Contenu et audit

La base est `a44c1da`. Quatre fichiers suivis remplacent les descriptions initiales de la vision. Les 29 autres fichiers sont nouveaux par rapport à cette base. Les 33 chemins ci-dessous constituent la liste exhaustive. Les fichiers de preuves sont des synthèses documentaires filtrées. Les sorties locales, environnements, caches, poids, vidéos, captures et archives restent hors de la sélection.

Depuis la sauvegarde des 24 fichiers d’avant livraison, les modifications concernent les annotations de types et docstrings des deux scripts d’analyse et de mesure, deux tests de benchmark et deux fiches techniques. Le test d’export simulé utilise un fichier temporaire, le test réel signale l’absence de ses ressources. La fiche de détection renvoie au pipeline disponible. La valeur d’inférence sur 300 images de 19310840 est arrondie à 39,96 s d’après le bilan, et le recouvrement des extraits est explicite. Aucune signature publique des modules applicatifs ni aucun réglage de production n’a changé.

## Procédure PowerShell pour une publication ultérieure

Exécuter depuis la racine et conserver le même terminal. Le premier bloc définit la liste et effectue uniquement des contrôles de lecture.

```powershell
$ErrorActionPreference = 'Stop'
$files = @(
    'configs/vision_cpu.toml'
    'configs/vision_cpu_fast.toml'
    'docs/contrats-interfaces.md'
    'docs/vision/README.md'
    'docs/vision/architecture.md'
    'docs/vision/detection.md'
    'docs/vision/evidence/benchmarks.csv'
    'docs/vision/evidence/manifest.md'
    'docs/vision/evidence/validation.json'
    'docs/vision/experimental-results.md'
    'docs/vision/integration-guide.md'
    'docs/vision/optimization.md'
    'docs/vision/pipeline.md'
    'docs/vision/presentation-professeur.md'
    'docs/vision/publication.md'
    'docs/vision/tracking.md'
    'monprojet/config.py'
    'monprojet/contracts.py'
    'monprojet/detector.py'
    'monprojet/pipeline.py'
    'monprojet/tracker.py'
    'scripts/analyze_vision.py'
    'scripts/benchmark_vision.py'
    'scripts/demo_detection.py'
    'scripts/demo_tracking.py'
    'scripts/demo_video.py'
    'scripts/demo_vision_integration.py'
    'tests/test_benchmark.py'
    'tests/test_config.py'
    'tests/test_contracts.py'
    'tests/test_detector.py'
    'tests/test_pipeline.py'
    'tests/test_tracker.py'
)
if ((git branch --show-current) -ne 'feature/ai-vision') { throw 'Branche inattendue' }
if ((git rev-parse HEAD) -ne 'a44c1daf1648966e574ca92b8776f02ee86c02c2') { throw 'Base modifiée, revoir la sélection' }
foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Absent $file" }
}
git status --short --untracked-files=all -- @files
git diff --check -- @files
if ($LASTEXITCODE -ne 0) { throw 'Différences à corriger' }
```

Après autorisation, indexer exclusivement cette liste. Examiner le diff indexé, qui inclut cette fois le contenu des fichiers nouveaux. S’arrêter si le contenu diffère de la contribution prévue.

```powershell
git add -- @files
if ($LASTEXITCODE -ne 0) { throw 'Indexation incomplète' }
git diff --cached --check -- @files
if ($LASTEXITCODE -ne 0) { throw 'Vérifier les espaces et conflits' }
$selected = @(git diff --cached --name-only -- @files)
if (Compare-Object $files $selected) { throw 'Liste indexée inattendue' }
git diff --cached --stat -- @files
git diff --cached -- @files
```

Après lecture, un seul commit de livraison. L’option `--only` limite le commit aux chemins cités et prend leur contenu courant. Vérifier qu’ils n’ont pas été réédités depuis l’indexation. La destination distante est explicitement la branche personnelle. En cas de refus du serveur, interrompre la publication et examiner la divergence sans forcer.

```powershell
if ((git branch --show-current) -ne 'feature/ai-vision') { throw 'Branche inattendue' }
git diff --quiet -- @files
if ($LASTEXITCODE -ne 0) { throw 'Des fichiers ont changé depuis la revue' }
git commit --only -m "feat(vision): implement and validate YOLO26n detection and ByteTrack tracking pipeline" -- @files
if ($LASTEXITCODE -ne 0) { throw 'Commit interrompu' }
git show --stat --oneline HEAD
git push origin HEAD:refs/heads/feature/ai-vision
if ($LASTEXITCODE -ne 0) { throw 'Publication interrompue' }
git status -sb -- @files
```

## Texte proposé pour une future Pull Request en brouillon

**Titre** — Détection YOLO26n, suivi ByteTrack et validation CPU de la vision

### Périmètre

Cette contribution de la personne 1 fournit les configurations, contrats typés, détection locale, lecture séquentielle, suivi, annotations, profils CPU et outils de mesure. Le comptage, l’évaluation des passages, la baseline, Streamlit et les intégrations MLOps restent dans leurs périmètres respectifs.

### Utilisation et intégration

Commencer par [le guide vision](README.md) et [l’exemple d’intégration](../../scripts/demo_vision_integration.py). `process_video(..., tracking=True)` réutilise les détections de l’image et crée une nouvelle session de suivi. Les rappels exposent métadonnées, `FrameResult`, aperçu BGR et progression. `VideoSummary` clôt le traitement. Le [guide d’intégration](integration-guide.md) décrit les coordonnées, l’arrêt volontaire et les statistiques.

### Vérification

283 tests réussis sur CPU avec les ressources locales. Les [preuves](evidence/manifest.md) couvrent 19 essais, dont quatre extraits de 300 images et une vidéo de 1 716 images à 7,88 images/s. La démo locale dure huit secondes. Les poids, clips et sorties vidéo ne font pas partie de la proposition.

### Limites à prendre en compte

Le CPU testé reste sous le temps réel. Les identifiants sont locaux à la session. Ruptures, doublons et changements de classe restent possibles. Sans références annotées, les mesures de débit et de stabilité ne permettent pas de conclure sur la précision des passages. Une revue des interfaces et de la reproductibilité est souhaitée avant toute intégration collective.
