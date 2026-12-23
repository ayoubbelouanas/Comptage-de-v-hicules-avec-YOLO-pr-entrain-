# Fiche du modèle : MaintAI, prédiction de panne

Version : 1.0.0 · Date : 21/12/2026 · Équipe : non renseignée dans le dépôt

## Ce que fait le modèle

MaintAI reçoit quatre mesures numériques d'une machine et estime une probabilité de panne. Le modèle est une régression logistique entraînée sur les variables standardisées ; l'API renvoie la probabilité et une alerte si elle atteint le seuil de 0,15. Un technicien interprète l'alerte et décide des vérifications ou interventions : la prédiction ne commande aucune action automatiquement.

## Données

Les données sont synthétiques et reproductibles (`python -m maintai.dataset`, graine 42) : 5 000 relevés, dont 13,6 % de pannes. Les variables sont `temperature_c` (°C), `vibration_mm_s` (mm/s), `load_pct` (%) et `runtime_hours` (heures cumulées). La cible `failure` vaut 1 en cas de panne. Le découpage stratifié, avec graine 42, donne 4 000 relevés d'entraînement et 1 000 de test.

## Performances

Sur le jeu de test et au seuil de 0,15 : rappel 0,875, précision 0,500, F1 0,636 et exactitude 0,864. La baseline « jamais de panne » obtient elle aussi une exactitude de 0,864, mais son rappel est nul. L'aire sous la courbe ROC est 0,944 et l'average precision est 0,760.

La matrice de confusion au seuil retenu est : 119 vrais positifs, 119 faux positifs, 17 faux négatifs et 745 vrais négatifs. Ces scores sont mesurés sur des données synthétiques de test et ne garantissent pas les mêmes performances sur un atelier réel.

## Seuil d'alerte

Seuil utilisé : 0,15 (valeur par défaut de `MAINTAI_THRESHOLD` dans `maintai/config.py`).

Le choix suit l'ADR 009 : pour une panne ratée estimée à 10 000 DH et une fausse alerte à 1 500 DH, le coût mesuré minimum sur les 1 000 relevés de test est 348 500 DH au seuil de 0,15. Le seuil théorique si les probabilités sont bien calibrées est 0,1304 ; le balayage testé par pas de 0,05 retient 0,15. Le seuil sera à recalibrer si les coûts, les données ou le procédé changent.

## Ce qui compte pour le modèle

Les coefficients standardisés, par ordre décroissant, sont : vibration (2,164), température (1,370), charge (1,248), heures (0,718). L'importance par permutation confirme cet ordre : 0,519, 0,171, 0,162 et 0,055 de baisse d'average precision. `POST /v1/explain` expose, pour un relevé, la probabilité, le logit de base et les contributions de chaque variable au logit. Ce sont des explications du calcul du modèle, pas des causes physiques.

## Limites

- L'entraînement et l'évaluation reposent sur des données synthétiques ; ils ne démontrent pas la performance sur des pannes réelles.
- Les données n'intègrent pas toutes les causes possibles (historique de réparation, type et âge des composants, environnement, opérateur, etc.).
- Une régression logistique modélise une relation linéaire sur le logit et peut manquer des interactions ou des comportements non linéaires.
- La calibration des probabilités, la stabilité dans le temps et la dérive des capteurs doivent être surveillées.
- Les validations d'entrée de l'API bornent les valeurs, mais une valeur valide hors de la plage de données d'entraînement peut rester peu fiable.

## Usage prévu

Outil d'aide au triage et à la maintenance préventive : signaler les relevés à examiner, fournir une estimation et aider à prioriser une inspection humaine. Il ne remplace ni le jugement d'un technicien ni les procédures de sécurité, ne prouve pas qu'une panne va survenir et ne doit pas déclencher seul un arrêt, une réparation ou une décision de sécurité.
