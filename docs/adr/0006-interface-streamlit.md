# ADR 0006 · Construire l'interface avec Streamlit

- **Statut** : acceptée
- **Date de la décision** : 25/12/2026
- **Responsable** : Ayoub BELOUANAS

## Contexte

Un utilisateur doit importer une vidéo, placer la ligne et lire les résultats sans modifier le code.

## Options comparées

| Option | Appréciation |
| --- | --- |
| **Streamlit** | Tout en Python, import de fichier, graphiques et lecteur vidéo inclus. |
| FastAPI et frontend JavaScript | Plus souple, mais deux bases de code et un protocole de tâches longues. |
| Gradio | Adapté à une démonstration de modèle, moins à un tableau de bord. |
| Application de bureau | Déploiement par poste, incompatible avec le conteneur. |

## Décision

Streamlit 1.57 avec une clé d'accès lue dans l'environnement ou `.env`, comparée en temps constant. Un mode démonstration fonctionne sans poids ni vidéo.

## Conséquences

- Le traitement est synchrone : une analyse occupe la session.
- La clé partagée convient à un usage local ; une exposition publique demanderait HTTPS et une vraie authentification.
