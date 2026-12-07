# Compte rendu · TP8, partie 1 : un LLM dans MaintAI, et la recherche par le sens

**Groupe :** …  ·  **Membres :** Ayoub BELOUANAS ·  **Date :** 07/12/2026

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP8.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).
> Quand une partie demande une **prédiction**, écrivez-la **avant** d'exécuter, et ne la corrigez pas ensuite.

---

## 1. Mise en place (dans `TP/TP8`)

Sortie de `ollama list` (les deux modèles) :

```
(base) sm@MacBookPro maintai-starter-tp8 % ollama list 
NAME                    ID              SIZE      MODIFIED       
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    2 minutes ago     
qwen2.5:1.5b            65ec06548149    986 MB    13 minutes ago  
```

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
16 failed, 57 passed, 3 warnings in 39.56s
```

## 2. Sprint 1 : du message du technicien à un incident vérifié

**Prédiction.** Sur les 5 messages de `messages.txt`, combien de réponses du LLM seront valides **sans** le schéma imposé ? Et avec ?

-> Sans : 1 réponse valide sur 5.  ·  Avec : 5 réponses valides sur 5.
Je prévois que le schéma aidera le LLM à respecter le format et les champs attendus. Cela ne garantit toutefois pas que les informations extraites seront toujours justes.

Votre classe `Incident` et votre fonction `extraire_incident` :

```python
class Incident(BaseModel):
    """Le formulaire que le LLM doit remplir."""
    # TODO sprint 1 : trois champs, avec leurs règles (voir le polycopié)
    
    machine: str
    
    symptome: Literal["surchauffe", "vibration", "bruit", "fuite", "arret", "autre"]
    urgence: int = Field(
        ge=1,
        le=3,
        description="Niveau d'urgence entre 1 (faible) et 3 (critique).",
    )
    temperature_c: float | None = Field(
        default=None,
        ge=-20,
        le=150,
        description="Température en °C, facultative, comprise entre -20 et 150.",
    )

def extraire_incident(message: str, llm: LLM) -> Incident:
    """Demande au LLM de remplir le formulaire ; vérifie ; renvoie l'erreur une fois ; abandonne."""
    consigne = (
        "Extrais l'incident de ce message de technicien. Réponds uniquement en JSON "
        f"avec les champs machine, symptome, urgence (1 à 3), temperature_c.\n\n{message}"
    )
    # TODO sprint 1 : au plus deux essais.
    for tentative in range(2):
        brut = llm(consigne)

        try:
            return Incident.model_validate_json(brut)
        except ValidationError as erreur:
            if tentative == 1:
                raise ValueError(
                    "Le LLM n'a pas produit de JSON valide"
                ) from erreur

            premier_message = erreur.errors()[0]["msg"]
            consigne += (
                "\n\nRéponse invalide. "
                f"Erreur Pydantic : {premier_message}. "
                "Corrige ta réponse et renvoie uniquement le JSON demandé."
            )
```

Sortie de `python -m maintai.llm "..."` pour deux messages, et le temps de réponse :

```
time python -m maintai.llm "la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin"
{"machine": "la presse 3", "symptome": "vibration", "urgence": 3, "temperature_c": 85.0}
python -m maintai.llm   0.85s user 0.23s system 26% cpu 4.154 total

time python -m maintai.llm "Compresseur C2 : bruit métallique au démarrage, rien d'urgent"
{"machine": "Compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}
python -m maintai.llm   0.56s user 0.11s system 34% cpu 1.977 total
```

Un incident **valide mais faux** que vous avez obtenu : le message, la réponse, et ce qui est faux.

```
time python -m maintai.llm "pompe P7 un peu chaude (62 degrés) mais tourne normalement"
{"machine": "Pompe P7", "symptome": "autre", "urgence": 2, "temperature_c": 62.0}
python -m maintai.llm   0.64s user 0.14s system 30% cpu 2.501 total
```

-> Le JSON est valide, mais le symptôme est classé « autre » alors que le message dit que la pompe est un peu chaude. L’urgence 2 peut aussi sembler excessive puisqu’elle tourne normalement.

## 3. Sprint 2 : chercher par le sens

**Prédiction.** Avec des morceaux de 30 mots, puis de 150 mots : lequel aura le meilleur hit@3 ? le meilleur hit@1 ? Pourquoi ?

-> Je prévois que les morceaux de 30 mots auront le meilleur hit@1, car ils sont plus courts et plus ciblés : le premier résultat devrait mieux correspondre à la question. Je prévois que les morceaux de 150 mots auront le meilleur hit@3, car ils contiennent davantage de contexte, ce qui peut aider à retrouver le bon passage parmi les trois résultats. Je vérifierai ces hypothèses avec les mesures.

Vos fonctions `decouper` et `chercher` :

```python
def decouper(texte: str, taille: int = 60, chevauchement: int = 15) -> list[str]:
    """Des morceaux de `taille` mots ; deux morceaux voisins partagent `chevauchement` mots."""
    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")
    # TODO sprint 2 : couper texte.split() en morceaux de `taille` mots, qui avancent de
    mots = texte.split()
    pas = taille - chevauchement

    # Chaque nouveau morceau commence après les mots communs au morceau précédent.
    morceaux = []
    debut = 0

    while debut < len(mots):
        fin = min(debut + taille, len(mots))
        morceaux.append(" ".join(mots[debut:fin]))

        # Arrête dès que le dernier mot est inclus, pour éviter un morceau inutile.
        if fin == len(mots):
            break

        debut += pas

    return morceaux

def chercher(question: str, index: Index, embed: Embedder, k: int = 3) -> list[dict]:
    """Les k morceaux les plus proches de la question, du plus proche au moins proche."""
    # TODO sprint 2 :
        # Le vecteur de la question doit être normalisé comme ceux de l'index.
    vecteur_question = normaliser(embed([question]))[0]

    # Le produit scalaire donne le cosinus avec chaque morceau de l'index.
    scores = index.vecteurs @ vecteur_question

    # argsort trie du plus petit au plus grand ; l'inversion met les meilleurs en premier.
    indices = np.argsort(scores)[::-1][:k]

    return [
        {
            "source": index.morceaux[i]["source"],
            "texte": index.morceaux[i]["texte"],
            "score": round(float(scores[i]), 3),
        }
        for i in indices
    ]

```

Sorties de `python -m maintai.rag.index` et `python -m maintai.rag.evaluate` (et `-k 1`) pour vos deux tailles :

```
python -m maintai.rag.index --taille 30 --chevauchement 10
118 morceaux de 30 mots (chevauchement 10), vecteurs de 1024 nombres, 67 s -> /Users/sm/Desktop/Emsi_5/Dev App AI/TP8/maintai-starter-tp8/index

python -m maintai.rag.evaluate
hit@3 = 0.80 (12/15 questions)
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Quelle pression doit-on avoir aux prises d'air de l'atelier ?

python -m maintai.rag.evaluate -k 1
hit@1 = 0.53 (8/15 questions)
  ratée : Que faire si la vibration dépasse 15 mm/s ?
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
  ratée : Quelles sont les étapes pour mettre une machine en sécurité avant de la réparer ?
  ratée : Pourquoi la presse 3 est-elle tombée en panne en 2024 ?
  ratée : Quelle pression doit-on avoir aux prises d'air de l'atelier ?
  ratée : Combien de temps faut-il pour recharger un chariot élévateur ?



python -m maintai.rag.index --taille 150 --chevauchement 30
22 morceaux de 150 mots (chevauchement 30), vecteurs de 1024 nombres, 35 s -> /Users/sm/Desktop/Emsi_5/Dev App AI/TP8/maintai-starter-tp8/index

python -m maintai.rag.evaluate
hit@3 = 0.87 (13/15 questions)
  ratée : Où faut-il jeter les chiffons pleins d'huile ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?

python -m maintai.rag.evaluate -k 1
hit@1 = 0.67 (10/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Le compresseur fait un bruit de métal quand il démarre, d'où ça vient ?
  ratée : Que se passe-t-il si la pompe tourne sans eau ?
  ratée : Où faut-il jeter les chiffons pleins d'huile ?
  ratée : Quand a-t-on changé la courroie du compresseur C1 ?

```

| Taille, chevauchement | Morceaux | Durée de l'index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| 30, 10 | 118 | 67 | 0,53 (8/15) | 0,80 (12/15) |
| 150, 30 | 20 | 35 | 0,67 (10/15) | 0,87 (13/15) |

Une question ratée : quel morceau la recherche a-t-elle rendu à la place, et pourquoi selon vous ?

-> Question ratée : Où faut-il jeter les chiffons pleins d’huile ?

```
python -m maintai.rag.index --question "Où faut-il jeter les chiffons pleins d'huile ?"
0.429  manuel_atelier.md                les poubelles ordinaires. Les huiles usagées sont vidées dans la cuve ...
0.368  procedure_lubrification.md       # Procédure : lubrification des roulements Un roulement mal graissé ch...
0.345  notice_tour.md                   # Notice : tour à commande numérique TN-400 (tours T1 et T2) ## Descri...
(base) sm@MacBookPro maintai-starter-tp8 % 
```
-> Le premier résultat était un morceau de manuel_atelier.md (score 0,429) qui parle des poubelles ordinaires et de la collecte des huiles usagées dans une cuve. Il est lié au sujet de l’huile, mais ne répond pas précisément au sort des chiffons huileux. Les autres résultats portent sur la lubrification des roulements et une notice de tour. La recherche rapproche donc des passages par leur vocabulaire, sans garantir que le passage retourné réponde à la question.



## 4. Décision : l'ADR 007 « taille des morceaux »

Copiez `docs/adr/000-modele.md` en `docs/adr/007-taille-des-morceaux.md` et remplissez-le avec **vos** mesures.

## 5. Questions de compréhension

1. Pourquoi `extraire_incident` reçoit-elle le LLM en paramètre ? Que se passerait-il dans la CI de GitHub sinon ?

-> extraire_incident reçoit le LLM en paramètre pour pouvoir lui fournir un faux LLM pendant les tests. Ainsi, la CI de GitHub peut tester la fonction sans lancer Ollama ni dépendre du réseau ; sinon, les tests pourraient échouer si Ollama n’est pas installé ou joignable, ou être lents et instables.

2. Votre test `test_une_reponse_invalide_est_renvoyee_une_fois_avec_l_erreur` passe. Prouve-t-il que le vrai modèle corrige ses erreurs ?

-> Non. Le test utilise un faux LLM qui renvoie des réponses définies à l’avance. Il vérifie que extraire_incident transmet l’erreur puis accepte une seconde réponse valide, mais il ne prouve pas que le vrai modèle saura corriger ses erreurs.

3. Pourquoi faut-il le même modèle d'embedding pour l'index et pour les questions ?

-> L’index et les questions doivent être encodés par le même modèle d’embedding pour que leurs vecteurs appartiennent au même espace et que leur comparaison par cosinus ait du sens. Avec deux modèles différents, les scores ne sont pas fiables, même si les vecteurs ont la même dimension.

4. Un score de 0,40 entre une question et un morceau : est-ce une bonne correspondance ?

-> Pas nécessairement. Un score de 0,40 est une similarité cosinus, pas une probabilité que le morceau réponde correctement. Il faut examiner le texte retourné et comparer les résultats sur plusieurs questions ; dans notre essai, un résultat à 0,429 était lié au sujet, mais ne répondait pas précisément à la question.


## 6. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?) :

…

## 7. Ce qui reste flou

…
