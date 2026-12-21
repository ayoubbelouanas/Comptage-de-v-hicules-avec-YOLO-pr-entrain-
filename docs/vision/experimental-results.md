# Résultats expérimentaux · vision sur CPU

**Décision de livraison.** Utiliser 640 pour la référence, 480 pour un aperçu rapide, `confidence_threshold=0.25`, `fuse_score=True` et `track_buffer=30`. Conserver la classe de l’observation courante. Les données ne permettent pas de désigner une configuration universellement optimale.

[19 essais en CSV](evidence/benchmarks.csv) · [Environnement et empreintes](evidence/validation.json) · [Protocole et tableaux par extrait](optimization.md) · [Guide principal](README.md)

## Détection sur image

Sur `yolo/bus.jpg`, les deux exécutions sur CPU donnent un bus, classe 5, avec une confiance de **92,3646 %**. L’[essai initial](detection.md) a pris 9,057 s de chargement et 572,46 ms au premier appel. La vérification de livraison donne 9,804 s et 421,37 ms, conversion comprise. Les imports différés et la préparation du prédicteur influencent ces durées.

Le modèle local fonctionne en mode `end2end=True`. Dans cette branche de la version testée, le post-traitement retourne les prédictions filtrées avant la NMS classique par recouvrement. Le paramètre IoU du détecteur est transmis mais n’effectue pas cette suppression. ByteTrack utilise toujours l’IoU pour ses propres associations. Une confiance sur un bus ne mesure pas la précision sur d’autres objets.

## Pistes · effet des observations faibles

Chaque ligne cumule deux passages de 150 images, de jour (12133151) et de nuit (13638303). Les ID sont additionnés par session. Les longueurs et interruptions excluent les prédictions seules.

| Cas | Seuil / fusion | YOLO | Suivies | Faibles suivies | ID | Pistes de 1 à 3 observations | Interruptions | Changements de classe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0,25 / oui | 1 590 | 1 365 | 0 | 44 | 12 | 71 | 68 |
| B | 0,10 / oui | 3 150 | 1 365 | 0 | 44 | 12 | 71 | 68 |
| C | 0,25 / non | 1 590 | 1 491 | 0 | 54 | 20 | 99 | 114 |
| D | 0,10 / non | 3 150 | 1 884 | 367 | 41 | 3 | 24 | 225 |

- A et B ont les mêmes pistes image par image. En seconde association avec fusion, le coût `1 − IoU × score` reste supérieur à 0,75 pour un score inférieur à 0,25. La limite est 0,5. Abaisser seulement le seuil ajoute 1 560 observations sans changer les pistes.
- À détections identiques, A et C diffèrent sur 294 des 300 images. La fusion agit aussi lors de la première association.
- D réduit les interruptions mais porte les changements de catégorie à 225. Sur la séquence nocturne, la durée cumulée d’absence monte de 85 à 96 images malgré la baisse du nombre d’interruptions. Il faudrait annoter les identités pour juger les associations.

### Rétention, catégories et pistes courtes

En relecture de A, 0,5 / 1 / 1,5 s donnent 12 / 25 / 38 images à 25 FPS et 30 / 60 / 90 à 59,94 FPS. Le passage de 30 à 12 sur le clip nocturne fait varier 11 images et augmente les ID de 21 à 22. Les buffers plus longs que 30 conservent davantage de candidats perdus sans modifier les sorties sur ces extraits. Dans le test synthétique à position fixe, une absence de 31 images peut encore conserver l’ID avec un buffer de 30.

Sur le clip de jour, les votes majoritaires sur 5 et 10 observations donnent 30 et 32 changements, les votes pondérés 28 et 26, contre 68 avec la classe courante. De nuit, ces cinq politiques en donnent zéro. Une baisse de 68 à 26 correspond à 61,8 % de changements en moins. Un vote peut retarder une nouvelle classe ou prolonger une erreur. Les données transmises restent brutes.

L’[inspection des pistes courtes](optimization.md#pistes-de-une-à-trois-observations) relève des sorties du cadre, des fragments possibles et des boîtes quasiment superposées. À l’image 121 de jour, les ID 2 et 103 recouvrent presque le même véhicule avec deux classes différentes. Supprimer toutes les pistes courtes pourrait écarter un passage proche d’une ligne future.

## Vitesse et taille d’entrée

Même réglage A, une répétition par clip, quatre threads vérifiés, trois appels de chauffe exclus. Les petites boîtes ont une aire inférieure à 1 024 pixels² dans l’image source. Les latences en ms proviennent de l’inférence seule. Chaque paire indique jour puis nuit.

| Taille | Tenseur H × L | Moyenne | Médiane | P95 | Débit cumulé (images/s) | YOLO | Petites boîtes |
|---|---|---|---|---|---:|---:|---:|
| 320 | 192 × 320 | 87,71 / 55,56 | 72,92 / 47,18 | 215,44 / 98,38 | 11,82 | 744 | 6 |
| 480 | 288 × 480 | 89,69 / 101,45 | 76,23 / 84,62 | 160,79 / 207,84 | 9,22 | 1 127 | 181 |
| 640 | 384 × 640 | 118,56 / 128,65 | 109,14 / 105,33 | 175,25 / 254,11 | 7,34 | 1 590 | 411 |

Diviser 300 par la somme des deux durées de boucle de chaque taille. L’écart observé entre 480 et 640 est d’environ +25,7 % de débit sur ce lot. Les passages sont uniques et non randomisés. L’ordre, la charge du poste et les traces influencent la mesure. La baisse du nombre de boîtes ne quantifie pas une perte de précision.

**Threads.** Dans le lot historique `grid`, la valeur 4 a été enregistrée avant le premier appel. La sélection CPU de la bibliothèque réinitialise ce réglage, avec 7 attendus sur ce poste. La valeur effective par essai n’est pas enregistrée. Les lots `sizes`, `validation` et `complete` indiquent 4 après initialisation. Éviter les conclusions de vitesse entre ces lots et `grid`. Seuls `grid` et `sizes` incluent le coût d’export JSONL.

## Validation vidéo avec le profil 640

| Clip | Images | Boucle (s) | Inférence (s) | Suivi (s) | Images/s | Pic RSS (Mio) |
|---|---:|---:|---:|---:|---:|---:|
| 12133151 | 300 | 38,43 | 34,77 | 0,745 | 7,81 | 440,3 |
| 13638303 | 300 | 43,20 | 39,13 | 0,859 | 6,94 | 438,5 |
| 19310840 | 300 | 44,21 | 39,96 | 1,039 | 6,79 | 441,9 |
| 3779621 | 300 | 43,04 | 38,82 | 1,122 | 6,97 | 440,8 |
| 19310840 en entier | 1 716 | 217,79 | 196,48 | 4,821 | 7,88 | 443,9 |

Les quatre extraits représentent 1 200 images et 1 200 appels mesurés. Sur 168,885 s, l’inférence occupe 90,4 % de la boucle. Le suivi prend 3,14 ms par image en moyenne. Pour la vidéo intégrale, 1 716 appels mesurés, 225,18 s avec préparation et chauffe, 68,64 s de source et fin `end_of_stream`. La mémoire résidente passe de 424,6 Mio après chauffe à 443,2 Mio à l’image 1 500, puis 396,8 Mio après fermeture. Échantillonnage toutes les 50 images et en fin de traitement. Un pic intermédiaire peut échapper au relevé.

Le total historique est de 8 × 150 + 6 × 150 + 4 × 300 + 1 716 = **5 016 images sur 19 passages**. Certaines images sont réutilisées. Les deux vérifications de livraison de huit images sont exclues de ce total.

## Tests et portée scientifique

| Série | Réussites | Couverture principale |
|---|---:|---|
| Configuration | 53 | Paramètres, TOML, chemins, entrées et sorties |
| Contrats | 52 | Types, invariants, données immuables, sérialisation |
| Détecteur | 41 | Prédiction, filtre, dessin, erreurs et bus réel |
| Pipeline | 75 | Cycle vidéo, rappels, interruptions, MP4 et quatre clips |
| Tracker | 46 | Associations, occultations, isolation et adaptation |
| Benchmark | 16 | Votes, profils, mémoire, exports, relecture et intégration |
| **Total** | **283** | **0 échec, 0 ignoré avec les ressources présentes** |

La validation établit le comportement technique dans les cas exercés. Les véhicules éloignés peuvent rester invisibles au détecteur, les classes fluctuer et les identités se fragmenter. Le débit ne suit pas la source en temps réel. Sans boîtes et identités de référence adaptées, impossible de calculer mAP, MOTA, IDF1 ou HOTA à partir de ces seules observations. Il faudrait également des passages annotés et le module de comptage pour en évaluer la précision.
