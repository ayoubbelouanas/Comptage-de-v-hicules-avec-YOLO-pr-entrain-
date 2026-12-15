# Ma contribution IA et vision par ordinateur

**Auteur Git** · `youneslakbab9-lab` · **Branche** · `feature/ai-vision` · **Code et résultats** · [`28a3676`](https://github.com/ayoubbelouanas/Comptage-de-v-hicules-avec-YOLO-pr-entrain-/commit/28a3676a20f178244e15774f05862085de9dca9f)

J’ai développé la partie du projet qui localise les véhicules dans une vidéo et relie leurs positions d’une image à la suivante. Mon module fournit à l’équipe les observations nécessaires au comptage. La décision de franchissement d’une ligne reste à la charge du module de comptage.

## De la vidéo aux pistes

1. **Détection.** J’ai intégré [YOLO26n pré-entraîné](../../monprojet/detector.py) avec Ultralytics et PyTorch. Le détecteur vérifie l’empreinte SHA-256 des poids locaux et charge le modèle une fois par instance. Il renvoie la classe, le score de confiance et la boîte en pixels dans l’image source pour les voitures, motos, bus et camions.
2. **Suivi.** J’ai adapté [ByteTrack](../../monprojet/tracker.py) pour réutiliser les détections issues d’un seul appel à YOLO par image. Les identifiants sont propres à chaque session vidéo. Le suivi avance même sur une image sans détection. Une piste n’est transmise que si elle correspond à une observation de l’image courante.
3. **Traitement vidéo.** J’ai mis en place la [lecture séquentielle avec OpenCV](../../monprojet/pipeline.py), le suivi optionnel, les aperçus annotés, la remontée de la progression et l’export MP4. Le pipeline vérifie le fichier produit avant de le rendre disponible et préserve les fichiers existants.
4. **Intégration.** J’ai défini les [paramètres](../../monprojet/config.py) et les [types de données](../../monprojet/contracts.py) partagés. Avec `tracking=True`, le rappel `on_frame` reçoit un `FrameResult` qui regroupe les détections et les véhicules suivis. Chaque `TrackedVehicle` expose notamment son identifiant, son horodatage et le milieu du bord inférieur de sa boîte (`reference_point`). L’interface peut recevoir l’image annotée séparément via `on_preview`.

## Comment j’ai choisi les réglages CPU

J’ai développé un [outil de mesure](../../scripts/benchmark_vision.py) et un [outil de relecture des traces](../../scripts/analyze_vision.py) pour comparer le débit, les interruptions de pistes et les changements de classe. Les [19 essais](evidence/benchmarks.csv) totalisent **5 016 images traitées**, avec réutilisation de certaines séquences.

### Taille d’entrée

J’ai comparé trois tailles sur les mêmes extraits de jour et de nuit, à raison de 150 images par extrait et de quatre threads CPU. Le débit correspond à 300 images divisées par la durée cumulée des deux boucles de traitement.

| Taille demandée | Débit (images/s) | Détections YOLO | Boîtes de moins de 1 024 pixels² |
|---|---:|---:|---:|
| 320 | 11,82 | 744 | 6 |
| [480 · aperçu](../../configs/vision_cpu_fast.toml) | 9,22 | 1 127 | 181 |
| [640 · référence](../../configs/vision_cpu.toml) | 7,34 | 1 590 | 411 |

J’ai retenu **640 pour l’analyse** car ce réglage conserve davantage de petites observations. **480 pour l’aperçu** offre environ 26 % de débit supplémentaire sur ces deux extraits. Chaque taille a été testée une fois par extrait. Les nombres de boîtes ne permettent pas de mesurer la précision.

### Continuité des pistes

Avec la fusion des scores activée, abaisser le seuil de confiance de 0,25 à 0,10 a fait passer les détections de 1 590 à 3 150 sur les deux extraits, pour les mêmes 1 365 observations suivies. À 0,10 sans fusion, les interruptions sont passées de 71 à 24 par rapport au réglage de référence, mais les changements de classe ont augmenté de 68 à 225.

J’ai donc conservé un seuil de **0,25** et la fusion des scores. J’ai aussi [comparé plusieurs durées de conservation des pistes et méthodes de vote sur les classes](optimization.md). Les deux profils gardent `track_buffer=30` et transmettent la classe de l’observation courante.

## Validation et limites

Le [bilan du 14 décembre 2026](evidence/validation.json) rapporte **283 tests réussis**, sans échec ni test ignoré, avec les ressources locales. Les six suites couvrent la configuration, les contrats de données, la détection, le traitement vidéo, le suivi et les outils de mesure.

Sur un Intel Core i5-1035G1, le profil 640 a traité les **1 716 images** de la vidéo `19310840` jusqu’à la fin du flux. La boucle a duré 217,79 s hors chargement et chauffe, soit **7,88 images/s** pour une source à 25 images/s. Le pic de mémoire résidente échantillonné a atteint 443,9 Mio. Sur ce poste, le traitement reste trop lent pour suivre la vidéo en temps réel.

Sur cette vidéo, YOLO a produit 11 549 détections et ByteTrack a associé 10 550 observations à 159 identifiants. Un véhicule visible sur plusieurs images produit plusieurs observations et peut changer d’identifiant après une occultation. **Les 159 identifiants ne permettent donc pas de déduire le nombre de véhicules ayant franchi une ligne.** Il faudrait des annotations indépendantes pour évaluer les détections, les identités et les passages.

## Reproduire et intégrer le travail

- Le [guide de démarrage](README.md) regroupe les démonstrations sur image et vidéo, les commandes de mesure et les tests.
- Le [guide d’intégration](integration-guide.md) et l’[exemple exécutable](../../scripts/demo_vision_integration.py) montrent comment exploiter les résultats image par image.
- La [synthèse expérimentale](experimental-results.md) et le [manifeste de validation](evidence/manifest.md) détaillent les essais, les ressources locales et les contrôles réalisés.
