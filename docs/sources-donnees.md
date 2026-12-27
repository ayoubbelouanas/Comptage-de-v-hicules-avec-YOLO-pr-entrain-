# Sources des données et méthodologie

## Modèle de référence

Le projet utilise YOLO26n pré-entraîné sur COCO. La référence scientifique
du jeu COCO figure dans [references.bib](references.bib) sous la clé
`lin2014coco` et porte le DOI
[10.1007/978-3-319-10602-1_48](https://doi.org/10.1007/978-3-319-10602-1_48).
La documentation du modèle est référencée sous `ultralyticsYolo26`.

Le texte LaTeX [methodologie.tex](methodologie.tex) emploie
`\cite{lin2014coco}` et les autres clés bibliographiques. Pour le compiler
depuis `docs/`, utiliser LaTeX et Biber.

```bash
pdflatex methodologie.tex
biber methodologie
pdflatex methodologie.tex
pdflatex methodologie.tex
```

## Vidéos du projet

Les quatre fichiers de `data/clips/` sont suivis par DVC. Les annotations
indiquent que les noms ressemblent à ceux de Pexels. Les liens d’origine,
auteurs et licences des clips restent à confirmer auprès de la personne
qui les a téléchargés. La référence `pexelsLicense` décrit les conditions
générales de Pexels, sans établir que ces clips en proviennent.

Pour chaque vidéo, ajouter une entrée bibliographique avec son auteur,
titre, URL originale et date de consultation une fois la provenance vérifiée.
Ajouter un DOI uniquement si la source en possède un. Les vidéos locales
n’ont actuellement aucun DOI confirmé. Ne pas leur attribuer le DOI de COCO.

## Images espacées de trois secondes

Pour préparer des images candidates à l’annotation, extraire une image
environ toutes les trois secondes. L’espacement réduit les répétitions
temporelles immédiates. Un même véhicule peut rester visible plus longtemps.
Le suivi et le comptage continuent à traiter les images successives.
Sans fine-tuning, cette extraction reste facultative pour une revue visuelle.
Elle ne remplace pas les images successives nécessaires à ByteTrack.

```bash
python -m scripts.extract_frames --video data/clips/19310840-hd_1280_720_25fps.mp4
```

Le dossier créé sous `results/frame_samples/` contient les images et un
manifeste avec la cadence, les indices, les temps et l’empreinte du clip.
Les temps sont calculés à partir de la cadence déclarée par OpenCV.
Fournir `--source-url`, `--license` et `--citation-key` après vérification
de la source. Un dossier existant n’est pas écrasé. Pour un autre essai,
choisir un nouveau chemin avec `--output`.

## Décision sur le fine-tuning

La version de développement ne réentraîne pas le modèle. Le pré-entraînement couvre les
quatre classes utilisées. Les annotations de passages présentes dans le
dépôt sont encore des brouillons et ne fournissent pas les boîtes de chaque
véhicule nécessaires à un entraînement supervisé.

Un fine-tuning pourrait être justifié par des erreurs persistantes sur des
scènes représentatives, mesurées après validation des annotations. Il
nécessiterait des images autorisées, des boîtes vérifiées et des ensembles
train/validation/test séparés par vidéo ou caméra. Comparer le candidat au
modèle initial sur le test réservé avant toute promotion. Les images espacées
restent des candidates et ne constituent pas à elles seules un jeu annoté.
Le moteur actuel vérifie l’empreinte du checkpoint de référence. Un nouveau
modèle demanderait une validation et une mise à jour explicite de ce contrôle.
