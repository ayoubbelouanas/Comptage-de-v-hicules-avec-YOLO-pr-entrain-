# Fiche du modèle : MaintAI, prédiction de panne

Version : 1.0.0 · Date : 21/12/2026 · Équipe : Ayoub BELOUANAS

## Ce que fait le modèle
MaintAI utilise une régression logistique avec standardisation des variables
pour estimer la probabilité de panne d'une machine à partir de quatre
mesures de capteurs.

Lorsque cette probabilité atteint le seuil défini, le modèle déclenche
une alerte. Le technicien reste responsable de la décision d'intervention.

## Données
Les données sont synthétiques et générées par maintai/dataset.py.

- Nombre de relevés : 5 000.
- temperature_c : température du moteur en °C.
- vibration_mm_s : vitesse de vibration en mm/s.
- load_pct : charge de la machine en pourcentage.
- runtime_hours : durée de fonctionnement cumulée en heures.
- Cible : failure, avec 0 pour une machine saine et 1 pour une panne.
- Taux de panne : environ 13,6 %.
- Entraînement : 80 %, soit 4 000 relevés.
- Test : 20 %, soit 1 000 relevés.

Le découpage est stratifié afin de conserver une proportion similaire
de pannes dans les deux ensembles.

## Performances
Résultats sur le jeu de test au seuil de 0,15 :

| Métrique | MaintAI | Baseline « jamais de panne » |
|---|---:|---:|
| Rappel | 0,875 | 0,000 |
| Précision | 0,500 | 0,000 |
| F1 | 0,636 | 0,000 |
| Exactitude | 0,864 | 0,864 |

La matrice de confusion contient 119 vrais positifs, 119 faux positifs,
17 faux négatifs et 745 vrais négatifs.

MaintAI détecte 87,5 % des pannes, tandis que la baseline n'en détecte
aucune.

## Seuil d'alerte
Seuil utilisé : 0,15

Le seuil a été choisi selon le coût des erreurs, conformément à l'ADR 009.

- Coût d'une panne ratée : 10 000 DH.
- Coût d'une fausse alerte : 1 500 DH.
- Seuil théorique : environ 0,130.
- Seuil empirique le moins cher : 0,15.

Le coût total est de 348 500 DH pour 1 000 relevés, contre 433 000 DH
avec l'ancien seuil de 0,30, soit une économie de 84 500 DH (19,5 %).

## Ce qui compte pour le modèle
| Variable | Coefficient | Importance par permutation |
|---|---:|---:|
| vibration_mm_s | 2,164 | 0,519 |
| temperature_c | 1,370 | 0,171 |
| load_pct | 1,248 | 0,162 |
| runtime_hours | 0,718 | 0,055 |

Les deux méthodes donnent le même classement. La vibration est la
variable la plus importante, suivie de la température, de la charge
et de la durée de fonctionnement.

La route POST /v1/explain permet d'expliquer une prédiction en calculant
les contributions de chaque variable sur l'échelle du logit.

Dans notre essai, le modèle obtient une probabilité de panne de 95,53 %,
principalement en raison des vibrations élevées.

## Limites
- Les données sont synthétiques et ne représentent pas nécessairement
  toutes les conditions d'utilisation industrielles.
- Le modèle utilise seulement quatre variables.
- Les valeurs éloignées des plages rencontrées pendant l'entraînement
  peuvent produire des prédictions peu fiables.
- Le modèle peut générer de fausses alertes et manquer certaines pannes.
- Une dérive des données peut réduire ses performances.
- Les contributions expliquent la prédiction du modèle sans établir
  la cause physique d'une panne.

## Usage prévu
MaintAI est destiné à assister les techniciens dans la maintenance
prédictive et la planification des inspections.

Il ne doit pas remplacer l'expertise humaine ni commander
automatiquement l'arrêt d'une machine.