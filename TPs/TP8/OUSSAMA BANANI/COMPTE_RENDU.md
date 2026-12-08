# Compte rendu du TP8 · Partie 1

**Groupe et membres** G2-oussama banani · **Date** 07/12/2026

## 1. Mise en place

Ligne finale du premier lancement de pytest, avant modification ou installation du code.

```text
18 failed, 55 passed, 2 warnings in 39.15s
```

Au premier lancement, PowerShell ne reconnaissait pas `ollama list`. La tentative de téléchargement portable a expiré après 300,6 s, avec 9 026 463 octets reçus sur 1 742 541 101. Cet échec initial a ensuite été résolu : Ollama a été téléchargé depuis la publication officielle GitHub avec winget et installé.

Lors de la validation finale :
- `python -m pip install -e .` installe MaintAI `0.6.0` en mode éditable.
- `ruff check .` affiche `All checks passed!`.
- `python -m pytest -q` affiche `73 passed, 2 warnings in 80.35s`.
- `ollama --version` affiche `ollama version is 0.40.21` et la CLI ouvre son menu interactif.
- Le serveur local répond sur `http://localhost:11434`. À la dernière vérification, `ollama list` ne retourne encore aucun modèle :

```text
NAME    ID    SIZE    MODIFIED
```

Les modèles `qwen2.5:1.5b` et `qwen3-embedding:0.6b` ne sont donc pas encore disponibles. Pour terminer leur installation :

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen3-embedding:0.6b
```

Les résultats présentés ci-dessous proviennent des doubles de test, pas de Qwen.

## 2. Du message du technicien à l'incident vérifié

**Prédiction formulée avant l'essai.** 2 réponses valides sur 5 sans schéma, 5 sur 5 avec le schéma.

```python
class Incident(BaseModel):
    """Le formulaire que le LLM doit remplir."""

    machine: str
    symptome: Literal["surchauffe", "vibration", "bruit", "fuite", "arret", "autre"]
    urgence: int = Field(ge=1, le=3)
    temperature_c: float | None = Field(default=None, ge=-20, le=150)


def extraire_incident(message: str, llm: LLM) -> Incident:
    """Demande au LLM de remplir le formulaire ; vérifie ; renvoie l'erreur une fois ; abandonne."""
    consigne = (
        "Extrais l'incident de ce message de technicien. Réponds uniquement en JSON "
        f"avec les champs machine, symptome, urgence (1 à 3), temperature_c.\n\n{message}"
    )
    try:
        return Incident.model_validate_json(llm(consigne))
    except ValidationError as erreur:
        consigne += f"\n\nRéponse invalide : {erreur}\nCorrige la réponse et renvoie uniquement le JSON."

    try:
        return Incident.model_validate_json(llm(consigne))
    except ValidationError as erreur:
        raise ValueError("Le LLM n'a pas produit de JSON valide") from erreur
```

Sorties de la commande d'extraction avec deux réponses JSON prédéfinies, injectées par un faux LLM. Les temps mesurent la validation et l'affichage locaux.

```text
Message : la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin
{"machine": "presse 3", "symptome": "surchauffe", "urgence": 3, "temperature_c": 85.0}
Durée mesurée : 6.209 ms

Message : Compresseur C2 : bruit métallique au démarrage, rien d'urgent
{"machine": "compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}
Durée mesurée : 0.184 ms
```

Résultat local déterministe sur cinq cas, obtenu avec des réponses JSON injectées par un double de test (aucun appel à Ollama) :

| Message | Incident produit | Temps local |
|---|---|---:|
| Presse 3 : surchauffe à 85 °C | presse 3 · surchauffe · urgence 3 · 85 °C | 4.793 ms |
| Compresseur C2 : bruit métallique au démarrage | compresseur C2 · bruit · urgence 1 · température absente | 0.062 ms |
| Tour T1 : fuite sous la table | tour T1 · fuite · urgence 2 · température absente | 0.024 ms |
| Pompe P4 : arrêt après surchauffe | pompe P4 · arrêt · urgence 3 · 95 °C | 0.017 ms |
| Bande transporteuse : arrêt à la commande | bande transporteuse · arrêt · urgence 2 · température absente | 0.015 ms |

Ces mesures vérifient uniquement la validation Pydantic et l'affichage local. Elles ne mesurent pas la qualité du modèle Qwen.

Exemple construit pour illustrer la limite du schéma. Pour « la presse 3 chauffe, 85 °C », la réponse `{"machine":"presse 3","symptome":"surchauffe","urgence":3,"temperature_c":58}` passe la validation. Elle donne 58 °C alors que le message indique 85 °C. Une observation sur le vrai modèle reste à relever.

## 3. Recherche dans les documents

**Prédiction formulée avant l'essai.** Les morceaux de 30 mots devraient favoriser le hit@1 en réduisant le contenu hors sujet. Ceux de 150 mots devraient favoriser le hit@3 en conservant ensemble le contexte et la réponse. Le chevauchement est fixé à 20 % dans les deux cas.

```python
def decouper(texte: str, taille: int = 60, chevauchement: int = 15) -> list[str]:
    """Des morceaux de `taille` mots ; deux morceaux voisins partagent `chevauchement` mots."""
    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")
    mots = texte.split()
    pas = taille - chevauchement
    morceaux = []
    for debut in range(0, len(mots), pas):
        fin = debut + taille
        morceaux.append(" ".join(mots[debut:fin]))
        if fin >= len(mots):
            break
    return morceaux


def chercher(question: str, index: Index, embed: Embedder, k: int = 3) -> list[dict]:
    """Les k morceaux les plus proches de la question, du plus proche au moins proche."""
    if k <= 0:
        return []
    vecteur_question = normaliser(embed([question]))[0]
    scores = index.vecteurs @ vecteur_question
    indices = np.argsort(-scores, kind="stable")[:k]
    return [
        {**index.morceaux[i], "score": round(float(scores[i]), 3)}
        for i in indices
    ]
```

Mesures sur les 15 questions fournies avec **Double de test lexical (sac de mots sur 256 dimensions)**. Les sorties ci-dessous proviennent des fonctions d'entrée des commandes avec le modèle lexical injecté. Les millisecondes du tableau correspondent à la construction en mémoire. La commande d'indexation affiche des secondes entières. Les scores et les durées ci-dessous vérifient la chaîne de recherche avec le double de test fourni. La comparaison sémantique avec Qwen reste à mesurer.

```text
$ python -m maintai.rag.index --taille 30 --chevauchement 6
103 morceaux de 30 mots (chevauchement 6), vecteurs de 256 nombres, 0 s -> C:\Users\ayman\Documents\Codex\2026-12-07\fa\work\tp8-index-lexical
$ python -m maintai.rag.evaluate
hit@3 = 0.33 (5/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ?
  ratée : La bande transporteuse ne bouge plus, que vérifier en premier ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Peut-on mélanger deux graisses différentes ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Combien de temps faut-il pour recharger un chariot élévateur ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?
  ratée : Quelle intervention a été faite sur la pompe P4 ?
$ python -m maintai.rag.evaluate -k 1
hit@1 = 0.20 (3/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ?
  ratée : La bande transporteuse ne bouge plus, que vérifier en premier ?
  ratée : Que se passe-t-il si la pompe tourne sans eau ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Peut-on mélanger deux graisses différentes ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Où faut-il jeter les chiffons pleins d'huile ?
  ratée : Combien de temps faut-il pour recharger un chariot élévateur ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?
  ratée : Quelle intervention a été faite sur la pompe P4 ?

$ python -m maintai.rag.index --taille 150 --chevauchement 30
22 morceaux de 150 mots (chevauchement 30), vecteurs de 256 nombres, 0 s -> C:\Users\ayman\Documents\Codex\2026-12-07\fa\work\tp8-index-lexical
$ python -m maintai.rag.evaluate
hit@3 = 0.47 (7/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ?
  ratée : Il y a une flaque d'huile sous le tour, que faire ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Peut-on mélanger deux graisses différentes ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Quelle intervention a été faite sur la pompe P4 ?
$ python -m maintai.rag.evaluate -k 1
hit@1 = 0.27 (4/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ?
  ratée : Il y a une flaque d'huile sous le tour, que faire ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Peut-on mélanger deux graisses différentes ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Où faut-il jeter les chiffons pleins d'huile ?
  ratée : Combien de temps faut-il pour recharger un chariot élévateur ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?
  ratée : Quelle intervention a été faite sur la pompe P4 ?
```

| Taille, chevauchement | Morceaux | Durée (s) | hit@1 | hit@3 |
|---|---:|---:|---:|---:|
| 30, 6 | 103 | 0.027 | 0.20 (3/15) | 0.33 (5/15) |
| 150, 30 | 22 | 0.008 | 0.27 (4/15) | 0.47 (7/15) |

À hit@3, « Le moteur de la presse est brûlant, faut-il l'arrêter ? » a échoué. Le passage classé premier vient de `rapport_incident_2024_03.md` (cosinus 0.509). Le passage attendu devait provenir de `procedure_surchauffe.md` et contenir « 85 °C ».

> # Rapport d'incident : presse 3, mars 2024 ## Faits Le 12 mars, la presse 3 s'est arrêtée en pleine production. Le technicien de nuit avait relevé une vibration de 18 mm/s deux heures plus tôt, sans arrêter la machine. ## Cause Un roulement du moteur de la pompe hydraulique était détruit, faute de graissage depuis plus de six mois. Le plan de lubrification n'avait pas été mis à jour après le changement du moteur. ## Conséquences Trois jours d'arrêt, remplacement du moteur et du roulement. ## Leçons Au-delà de 15 mm/s, la machine doit être arrêtée dans l'heure, même la nuit. Le plan de lubrification est revu après chaque remplacement de pièce.

Le modèle lexical est sensible aux mots communs comme « presse » et « moteur ». Le rapport retrouvé traite d'une panne liée aux vibrations et au graissage, ce qui explique le décalage avec la question sur la surchauffe.

## 4. Décision d'architecture

Voir [ADR 007](docs/adr/007-taille-des-morceaux.md).

## 5. Questions de compréhension

1. Le paramètre `llm` permet d'injecter une fonction déterministe dans les tests et Ollama en service. La CI contrôle ainsi les réponses et les erreurs sans télécharger de modèles ni démarrer un serveur. Un appel direct au modèle ferait dépendre la CI de la disponibilité du serveur et du comportement du modèle.
2. Le test vérifie l'envoi d'une deuxième consigne contenant l'erreur et l'acceptation d'une réponse correcte. Le double retourne une réponse valide prédéfinie. La capacité de correction de Qwen se mesure avec de vrais appels.
3. Les vecteurs de l'index et des questions doivent partager les mêmes dimensions et le même espace de représentation. Avec deux modèles différents, des coordonnées de même taille peuvent avoir des significations différentes. Un changement de modèle impose de reconstruire l'index.
4. Un cosinus de 0,40 s'interprète relativement aux autres passages et aux résultats sur des questions annotées. La pertinence dépend du corpus, du modèle et du contenu du passage. Un seuil d'acceptation peut se régler sur les questions d'évaluation.

## 6. Rendu Git

Le projet MaintAI est publié dans le dépôt du groupe, sous `tp/tp8`, sur la branche `main`.
Le dépôt parent possède déjà un workflow à sa racine qui exécute le dossier `projet`.
GitHub ne charge pas le workflow de MaintAI imbriqué dans `tp/tp8/.github/workflows/ci.yml` ;
pour automatiser les tests de ce TP, il faut intégrer ses étapes au workflow racine avec
`working-directory: tp/tp8`.

## 7. Points à vérifier

- Après installation des deux modèles Qwen, mesurer sur cette machine la conformité et l'infidélité de plusieurs incidents.
- Refaire l'extraction réelle avec les cinq messages ci-dessus et conserver les consignes, les réponses JSON et les durées.
- Comparer les résultats sémantiques à l'évaluation lexicale ci-dessus pour les tailles 30/6 et 150/30.
- Vérifier la stabilité du classement sur des reformulations des questions et sur de nouveaux documents.
