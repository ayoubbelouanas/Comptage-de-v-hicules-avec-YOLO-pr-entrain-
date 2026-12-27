# Décisions d'architecture (ADR)

Chaque fiche décrit le contexte, les options, la décision et ses conséquences. Elles ont été rédigées le 27/12/2026, a posteriori, à partir de l'étude de conception, des documents techniques et de l'historique Git. La comparaison des options a été reconstituée à cette occasion : l'équipe doit la relire.

| N° | Décision | Date | Responsable |
| --- | --- | --- | --- |
| [0001](0001-yolo26n-preentraine.md) | Détecter avec YOLO26n pré-entraîné, sans fine-tuning | 26/10/2026 (conception), 14/12/2026 (mise en œuvre) | Younes LAKBAB, équipe |
| [0002](0002-suivi-bytetrack.md) | Suivre les véhicules avec ByteTrack | 14/12/2026 | Younes LAKBAB |
| [0003](0003-comptage-ligne-virtuelle.md) | Compter par franchissement orienté d'une ligne virtuelle | 15/12/2026 | Oussama BANANI |
| [0004](0004-baseline-mog2.md) | Comparer à une baseline OpenCV MOG2 | 15/12/2026 | Oussama BANANI |
| [0005](0005-pytorch-cpu-versions-figees.md) | Exécuter sur CPU avec des versions figées | 13/12/2026 | Younes LAKBAB |
| [0006](0006-interface-streamlit.md) | Construire l'interface avec Streamlit | 25/12/2026 | Ayoub BELOUANAS |
| [0007](0007-docker-compose.md) | Déployer avec Docker et Docker Compose | 25/12/2026 | Ayoub BELOUANAS, Mohamed NEJJARI |
| [0008](0008-dvc-donnees.md) | Versionner les vidéos avec DVC | 06/12/2026 | Ayoub BELOUANAS |
| [0009](0009-mlflow-experiences.md) | Tracer le modèle et les évaluations avec MLflow | 06/12/2026, étendu le 25/12/2026 | Ayoub BELOUANAS, Mohamed NEJJARI |
| [0010](0010-observabilite.md) | Superviser avec Prometheus, Tempo et Grafana | 25/12/2026 | Mohamed NEJJARI |
| [0011](0011-qualite-ci.md) | Contrôler la qualité avec pytest, Ruff et GitHub Actions | 25/12/2026 | Ayoub BELOUANAS, Mohamed NEJJARI |
| [0012](0012-explicabilite-par-regle.md) | Expliquer les passages par la règle géométrique | 25/12/2026 | Ayoub BELOUANAS |

Pour une nouvelle décision, créer la fiche suivante. Une décision remplacée garde sa fiche, avec le statut « remplacée par ADR n° … ».

Le [rapport](../rapport/rapport.pdf) reprend ces choix avec leurs références scientifiques.
