# ADR 000 : [titre de la décision]

Date : [30/11/2026] · Auteurs : [Ayoub BELOUANAS]

## Contexte
MaintAI doit pouvoir être installé sur le PC d’un camarade, qui ne dispose ni du code source ni de Python. Le déploiement doit utiliser une version testée et permettre de revenir rapidement à la version précédente.

## Options étudiées
1. Construire l’image directement sur le PC de déploiement : cela évite de télécharger une image depuis un registre, mais exige d’y transférer le code et d’y construire l’image.
2. Publier une image Docker versionnée sur GHCR et fournir séparément le modèle et les données comme artefact : le déploiement est reproductible et le code source n’a pas besoin d’être sur le PC, mais il faut récupérer l’artefact et configurer les fichiers de déploiement.

## Décision
Nous choisissons l’image versionnée publiée sur GHCR par GitHub Actions. Le modèle et les données proviennent de l’artefact du même run ; Docker Compose lance les services, et la variable `MAINTAI_IMAGE` dans `.env` sélectionne la version à utiliser.

## Conséquences
Le PC de déploiement n’a besoin que de Docker, du fichier Compose, du fichier `.env`, du modèle et des données ; il n’a besoin ni de Python ni du code source. Pour revenir à une version précédente, il suffit de remettre son tag dans `MAINTAI_IMAGE` et de relancer Docker Compose. Cette méthode dépend de GHCR et nécessite de maintenir correctement les tags, le modèle, les données et le fichier `.env`.
