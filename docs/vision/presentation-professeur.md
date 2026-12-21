# Présenter la partie IA et vision

[Guide pratique](README.md) · [Schémas](architecture.md) · [Chiffres et limites](experimental-results.md)

## A · Proposition d’oral de cinq minutes

### 0 min à 45 s · Le problème

« Notre projet vise à compter les véhicules qui franchissent une ligne dans une vidéo de circulation. Je suis responsable de la partie IA et vision. Mon travail consiste à localiser les véhicules, à déterminer leur catégorie et à relier leurs positions d’une image à la suivante.

Imaginons une voiture qui reste visible pendant deux secondes dans une vidéo à 25 images par seconde. Elle peut produire cinquante observations. Si on additionne simplement les boîtes, on risque d’annoncer cinquante voitures. C’est pour cette raison que j’ai séparé la détection, le suivi et la décision de passage. »

### 45 s à 1 min 35 · Du fichier à la détection

« Je commence par ouvrir le fichier avec OpenCV. Je vérifie les dimensions et la cadence, puis je lis les images dans l’ordre. Le modèle choisi est YOLO26n pré-entraîné. Cette variante compacte fonctionne sur le processeur de mon ordinateur. J’ai conservé les poids existants et je vérifie leur empreinte avant de les charger.

Pour chaque image, je demande les voitures, motos, bus et camions. Le modèle me donne un rectangle, une catégorie et un score de confiance. Sur notre image de démonstration, il détecte un bus avec environ 92,36 % de confiance. C’est le score de cette observation particulière. Pour juger la qualité générale, il faudrait comparer beaucoup de prédictions à des annotations. »

### 1 min 35 à 2 min 30 · D’une détection à une piste

« Je charge le modèle une fois par détecteur. Pour chaque image, un seul appel produit les observations utilisées ensuite par ByteTrack. Ce suivi estime la position probable de chaque véhicule et cherche les boîtes compatibles avec les pistes déjà connues.

Quand une voiture passe derrière une autre, sa piste peut rester en mémoire quelques images. Si une observation compatible revient, le tracker peut récupérer son identifiant. Pendant l’absence, je ne transmets aucune position prédite seule comme observation certaine.

Pour chaque piste publiée, je fournis aussi le centre inférieur du rectangle. Sur une vue oblique, ce point approche la position du véhicule sur la route. Il permet à mon collègue de travailler dans les coordonnées de la vidéo originale. »

### 2 min 30 à 3 min 35 · Les essais

« J’ai comparé quatre réglages de confiance et d’association sur une route de jour et une route de nuit. Avec la fusion des scores activée, passer de 0,25 à 0,10 donne 1 560 observations supplémentaires, mais les pistes publiées restent identiques sur les 300 images comparées.

En désactivant la fusion et en baissant le seuil, j’obtiens moins d’interruptions. En revanche, les changements de catégorie passent de 68 à 225. J’ai donc conservé le réglage initial comme référence.

J’ai aussi testé un vote sur les dix dernières observations. Il réduit les changements de catégorie de 68 à 26 sur l’extrait de jour. Ce résultat montre que le libellé varie moins. Une catégorie erronée peut aussi devenir stable. Le vote reste donc expérimental. »

### 3 min 35 à 4 min 25 · La démonstration et les performances

« Regardons maintenant le point sous chaque véhicule et son identifiant. On peut suivre le déplacement et constater que certains véhicules lointains restent sans boîte. J’ai testé trois tailles d’entrée. À 480, l’aperçu est généralement plus rapide sur nos deux extraits. À 640, on obtient davantage de petites observations. J’ai fourni les deux profils.

Sur une vidéo complète de 1 716 images, le programme atteint la fin du fichier à 7,88 images traitées par seconde. La vidéo source en contient 25 par seconde. Le traitement est donc plus lent que la lecture normale, même si la vidéo enregistrée conserve sa cadence originale. »

### 4 min 25 à 5 min · La livraison

« Les 283 tests vérifient entre autres les données, les erreurs, le suivi et les échanges entre modules. J’ai transmis une interface qui envoie les résultats structurés, les images annotées, la progression et le bilan final. Les autres membres peuvent s’en servir pour le comptage, l’affichage et la reproductibilité.

Pour la suite, je proposerais d’annoter des passages difficiles, notamment les occultations et les doublons. On pourrait alors évaluer les erreurs réelles et choisir les paramètres en fonction de la qualité du comptage. »

## B · Démonstration pratique

| Ordre | Support | Ce qu’il faut montrer |
|---|---|---|
| 1 | [Architecture](architecture.md) | Une inférence fournit les détections et alimente le suivi. |
| 2 | `yolo/bus.jpg` et terminal | Montrer la catégorie et la confiance individuelle. |
| 3 | [Exemple d’intégration](../../scripts/demo_vision_integration.py) | Repérer `on_frame`, `reference_point` et la progression. |
| 4 | `results/vision_final_demo_ids.mp4` | Lire les huit secondes locales si la présentation est autorisée. Suivre un ID et son point, puis montrer une limite. |
| 5 | [Synthèse](experimental-results.md) et [preuves](evidence/manifest.md) | Comparer deux réglages, distinguer vitesse et qualité, montrer le résultat des tests. |

Les lancements séparés rechargent les poids. Préparer les terminaux et le bilan de tests avant l’oral. Pour tenir cinq minutes, réserver les exécutions longues aux questions. La démonstration reste locale. Aucune capture n’est jointe aux documents.

```powershell
$py = '.\.venv-validation\Scripts\python.exe'
$clip = 'data/clips/19310840-hd_1280_720_25fps.mp4'
& $py -B -m scripts.demo_detection --image yolo/bus.jpg
& $py -B -m scripts.demo_video --video $clip --max-frames 5
& $py -B -m scripts.demo_tracking --video $clip --max-frames 12
& $py -B -m scripts.demo_vision_integration --config configs/vision_cpu.toml --video $clip --max-frames 12
& $py -B -m scripts.demo_vision_integration --config configs/vision_cpu_fast.toml --video $clip --max-frames 12
& $py -B -m pytest tests/test_config.py tests/test_contracts.py tests/test_detector.py tests/test_pipeline.py tests/test_tracker.py tests/test_benchmark.py -v -p no:cacheprovider
```

Pour un autre poste, suivre le [guide d’installation](README.md#préparer-le-poste) et adapter `$py`. Si une vidéo manque, vérifier les ressources avant l’oral. Afficher le bilan de validation daté en expliquant que la mesure vient du poste testé.

## C · Vingt questions possibles

1. **Pourquoi un modèle pré-entraîné ?** Les catégories utiles sont déjà apprises. Cela permet de travailler sur le suivi sans entraîner un réseau sur un nouveau jeu local.
2. **Pourquoi YOLO26n ?** C’est la variante compacte retenue dans le dépôt. Elle s’exécute sur notre CPU. Nous n’avons pas comparé toutes les variantes.
3. **Pourquoi OpenCV ?** Pour ouvrir les MP4, lire les images BGR, tracer les boîtes et encoder une sortie à la cadence source.
4. **Détection, suivi, comptage ?** La détection localise un objet sur une image. Le suivi associe des observations dans le temps. Le comptage applique ensuite une règle de passage définie par la personne 2.
5. **Comment fonctionne ByteTrack ?** Il associe d’abord des détections fortes aux pistes candidates. Une seconde association peut exploiter des détections faibles pour certaines pistes encore actives. Les seuils et la fusion conditionnent cette possibilité.
6. **À quoi sert Kalman ?** Il prédit une position probable à partir de l’état précédent et corrige cette estimation avec une nouvelle mesure.
7. **Qu’est-ce que l’IoU ?** L’aire commune de deux rectangles divisée par l’aire de leur union. Elle vaut 1 pour deux boîtes identiques, 0 sans recouvrement.
8. **Pourquoi le centre inférieur ?** Il se rapproche du contact avec la route. Une boîte tronquée peut décaler ce point.
9. **Pourquoi quatre classes COCO ?** Elles correspondent aux voitures (2), motos (3), bus (5) et camions (7) du cahier des charges. Les autres catégories sont filtrées.
10. **Pourquoi 0,25 ?** Avec la fusion active, abaisser le seuil à 0,10 n’a changé aucune piste sur nos deux extraits de réglage.
11. **Quel est le rôle de `fuse_score` ?** Il combine recouvrement et confiance. Un score faible peut empêcher une association malgré une bonne proximité géométrique.
12. **À quoi sert `track_buffer` ?** Il règle la rétention nominale des pistes perdues en images. Trente images représentent 1,2 s à 25 FPS et environ 0,5 s à 59,94 FPS.
13. **Pourquoi deux profils ?** À 640 on observe davantage de petits véhicules. À 480 l’aperçu demande moins de temps sur les extraits mesurés.
14. **Comment éviter une deuxième inférence ?** J’envoie à ByteTrack les boîtes de l’unique appel à `detect`, sans demander un autre passage du modèle.
15. **Comment gérer les occultations ?** Le tracker conserve temporairement la piste. Un retour peut retrouver l’ID, avec un risque d’erreur ou de changement d’identité.
16. **Pourquoi lire les images dans l’ordre ?** L’état du tracker dépend du passé. Cette lecture limite aussi la mémoire nécessaire aux images.
17. **Que prouvent les 283 tests ?** Ils vérifient des comportements précis, des cas d’erreur et de vraies intégrations. Ils ne garantissent pas la justesse de chaque association.
18. **Pourquoi la confiance du bus ne donne-t-elle pas la précision globale ?** Un seul score ne renseigne ni sur les objets oubliés ni sur les fausses détections dans d’autres scènes.
19. **Quelles limites demeurent ?** Les petites silhouettes, les doublons, les interruptions, les classes variables, le débit CPU et l’absence de vérité terrain adaptée.
20. **Comment se fait l’échange avec l’équipe ?** Par des fonctions de rappel recevant les objets typés et les aperçus, un bilan final et des exports expérimentaux JSON et CSV documentés.
