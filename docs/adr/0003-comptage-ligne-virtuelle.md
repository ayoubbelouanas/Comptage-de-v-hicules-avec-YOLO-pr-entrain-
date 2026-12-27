# ADR 0003 · Compter par franchissement orienté d'une ligne virtuelle

- **Statut** : acceptée
- **Date de la décision** : 15/12/2026
- **Responsable** : Oussama BANANI

## Contexte

Le nombre d'identifiants n'est pas un nombre de passages. La règle doit donner le sens, éviter les doublons et rester vérifiable.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **Segment orienté, bande morte et mémoire des pistes** | Règle géométrique explicable, testable sans modèle. |
| Zone d'entrée et zone de sortie | Plus robuste aux pertes de piste, mais deux zones à placer par vidéo. |
| Nombre d'identifiants distincts | Faux dès qu'un identifiant se fragmente. |
| Modèle appris | Aucune donnée d'entraînement et décision opaque. |

## Décision

Point de référence au centre inférieur de la boîte, hystérésis de 4 px, oubli après 30 images d'absence, catégorie par vote pondéré. Règle par défaut : `once_per_track`. L'option `once_per_direction` compte aussi le retour après un demi-tour.

## Conséquences

- Chaque passage peut être expliqué par deux positions et une ligne.
- Un demi-tour n'est compté qu'une fois par défaut.
- La qualité dépend du placement de la ligne par l'utilisateur.
