# ADR 009 : choisir le seuil d'alerte par le coût

Date : 21/12/2026 · Auteurs : équipe MaintAI (noms non renseignés)

## Contexte

Le seuil par défaut de 0,30 donne trop de pannes manquées au regard de leur coût. Le seuil doit refléter les conséquences opérationnelles des faux négatifs et des fausses alertes, et rester mesurable sur le jeu de test.

## Options étudiées

1. **Conserver 0,30** : seuil historique simple ; sur 1 000 relevés de test, 34 pannes manquées et 62 fausses alertes, pour un coût estimé de 433 000 DH.
2. **Choisir le seuil au meilleur F1, 0,35** : équilibre rappel/précision sans tenir compte de la différence de coût des erreurs ; 38 pannes manquées, 53 fausses alertes et 459 500 DH.
3. **Choisir le seuil au coût minimum, 0,15** : 17 pannes manquées et 119 fausses alertes, pour un coût estimé de 348 500 DH. Le seuil théorique sous calibration parfaite est 1 500 / (10 000 + 1 500) = 0,1304 ; le balayage de 0,05 à 0,95 par pas de 0,05 trouve 0,15 comme meilleur seuil mesuré.

## Décision

Adopter 0,15 comme seuil par défaut. Les hypothèses de coût sont 10 000 DH par panne ratée et 1 500 DH par fausse alerte. Sur les 1 000 relevés de test, le modèle émet 238 alertes (119 vraies et 119 fausses), manque 17 pannes sur les 136 pannes réelles, et estime le coût total à 348 500 DH. À seuil 0,30, il émet 164 alertes et manque 34 pannes ; le choix retenu ajoute 74 alertes, évite 17 pannes manquées et réduit le coût estimé de 84 500 DH.

Le meilleur F1 est à 0,35 (F1 = 0,683), mais minimise une mesure qui traite les deux types d'erreurs de manière équilibrée. Il ne répond donc pas à la préférence métier pour éviter les pannes coûteuses.

## Conséquences

Le seuil est configurable par `MAINTAI_THRESHOLD` et la valeur par défaut est 0,15. Le seuil sélectionné réduit le coût sur le jeu synthétique évalué, au prix d'un nombre supérieur d'inspections liées aux fausses alertes. Les coûts sont des hypothèses et non des coûts constatés ; le seuil doit être réévalué avec des données d'atelier, des coûts validés et une surveillance de la calibration et de la dérive.
