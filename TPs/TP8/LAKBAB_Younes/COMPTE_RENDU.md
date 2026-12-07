# Compte rendu · TP8, partie 1 : un LLM dans MaintAI, et la recherche par le sens

**Groupe :** 1  ·  **Membres :** LAKBAB Younes  ·  **Date :** 07/12/2026, 11:30

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP8.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).
> Quand une partie demande une **prédiction**, écrivez-la **avant** d'exécuter, et ne la corrigez pas ensuite.

---

## 1. Mise en place (dans `TP/TP8`)

Sortie de `ollama list` (les deux modèles) :

```
NAME                    ID              SIZE      MODIFIED       
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    20 minutes ago    
qwen2.5:1.5b            65ec06548149    986 MB    20 minutes ago  
```

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
16 failed, 57 passed, 4 warnings in 80.20s (0:01:20)
```

## 2. Sprint 1 : du message du technicien à un incident vérifié

**Prédiction.** Sur les 5 messages de `messages.txt`,
combien de réponses du LLM seront valides sans le
schéma imposé ? Et avec ?

Sans : 2/5 · Avec : 5/5

Sans schéma imposé, le LLM peut produire du texte
supplémentaire, oublier des champs ou générer des
valeurs incorrectes.

Avec le schéma JSON imposé, les réponses devraient
davantage respecter la structure attendue.

Votre classe `Incident` et votre fonction `extraire_incident` :

```python
class Incident(BaseModel):
    """Le formulaire que le LLM doit remplir."""

    machine: str

    symptome: Literal[
        "surchauffe",
        "vibration",
        "bruit",
        "fuite",
        "arret",
        "autre"
    ]

    urgence: int = Field(ge=1, le=3)

    temperature_c: float | None = Field(
        default=None,
        ge=-20,
        le=150
    )

def extraire_incident(message: str, llm: LLM) -> Incident:
    """Demande au LLM de remplir le formulaire ;
    vérifie ; renvoie l'erreur une fois ; abandonne.
    """

    consigne = (
        "Extrais l'incident de ce message de technicien. "
        "Réponds uniquement en JSON "
        f"avec les champs machine, symptome, "
        f"urgence (1 à 3), temperature_c.\n\n{message}"
    )

    # Deux tentatives maximum
    for tentative in range(2):

        # Envoyer la consigne au LLM
        brut = llm(consigne)

        try:
            # Lire et valider la réponse JSON
            return Incident.model_validate_json(brut)

        except ValidationError as err:

            # Récupérer le premier message d'erreur
            erreur = err.errors()[0]["msg"]

            # Ajouter l'erreur à la consigne
            consigne += f"\nRéponse invalide : {erreur}"

    # Abandonner après deux réponses invalides
    raise ValueError("Le LLM n'a pas produit de JSON valide")
```

Sortie de `python -m maintai.llm "..."` pour deux messages, et le temps de réponse :

```
========== MESSAGE 1 ==========
la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin
{"machine": "la presse 3", "symptome": "vibration", "urgence": 3, "temperature_c": 85.0}
Temps de reponse : 11.87 secondes

========== MESSAGE 2 ==========
Compresseur C2 : bruit métallique au démarrage, rien d'urgent
{"machine": "Compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}
Temps de reponse : 158.12 secondes
```

**Un incident valide mais faux ou incomplet que vous avez obtenu :
le message, la réponse, et ce qui est faux.**

**Message :**
La presse 3 chauffe, 85 °C, et vibre fort depuis ce matin.

**Réponse du LLM :**

```json
{
  "machine": "la presse 3",
  "symptome": "vibration",
  "urgence": 3,
  "temperature_c": 85.0
}
```

**Analyse :**

La réponse est acceptée par Pydantic, car tous les champs
respectent le schéma défini dans la classe Incident.

Cependant, le message signale deux symptômes : la surchauffe
et la vibration. Le LLM a retenu uniquement la vibration
dans le champ symptome.

Cette perte d'information est également liée à la conception
du schéma, qui n'autorise qu'un seul symptôme par incident.

Cela montre que la validation par Pydantic garantit la
conformité des données au schéma, mais ne garantit ni leur
exactitude ni leur exhaustivité.

## 3. Sprint 2 : chercher par le sens

**Prédiction.** Avec des morceaux de 30 mots, puis de
150 mots : lequel aura le meilleur hit@3 ? Le meilleur
hit@1 ? Pourquoi ?

Je prédis que les morceaux de 150 mots auront un
meilleur hit@3, car ils contiennent davantage de
contexte et risquent moins de séparer une information
importante.

Je prédis que les morceaux de 30 mots auront un
meilleur hit@1, car ils sont plus précis et contiennent
moins d'informations non pertinentes.

Ces hypothèses seront vérifiées expérimentalement.

Vos fonctions `decouper` et `chercher` :

```python
def decouper(
    texte: str,
    taille: int = 60,
    chevauchement: int = 15
) -> list[str]:

    if not 0 <= chevauchement < taille:
        raise ValueError(
            "Il faut 0 <= chevauchement < taille"
        )

    mots = texte.split()
    morceaux = []

    pas = taille - chevauchement

    for debut in range(0, len(mots), pas):

        fin = debut + taille

        morceau = " ".join(mots[debut:fin])

        morceaux.append(morceau)

        if fin >= len(mots):
            break

    return morceaux

def chercher(
    question: str,
    index: Index,
    embed: Embedder,
    k: int = 3
) -> list[dict]:

    # 1. Calculer le vecteur de la question
    q = normaliser(embed([question]))[0]

    # 2. Calculer les similarités cosinus
    scores = index.vecteurs @ q

    # 3. Trier les scores par ordre décroissant
    indices = np.argsort(scores)[::-1][:k]

    # 4. Retourner les k meilleurs morceaux
    resultats = []

    for i in indices:
        resultats.append({
            "source": index.morceaux[i]["source"],
            "texte": index.morceaux[i]["texte"],
            "score": round(float(scores[i]), 3)
        })

    return resultats
```

Sorties de `python -m maintai.rag.index` et `python -m maintai.rag.evaluate` (et `-k 1`) pour vos deux tailles :

```
55 morceaux de 60 mots (chevauchement 15), vecteurs de 1024 nombres, 44 s -> C:\Users\youne\OneDrive\Bureau\maintai-starter-tp8\index

hit@3 = 0.87 (13/15 questions)
  ratée : Le moteur de la presse est brûlant, faut-il l'arrêter ?
  ratée : Tous les combien faut-il vidanger l'huile de la presse hydraulique ?
```

| Taille, chevauchement | Morceaux | Durée de l'index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| 60, 15 (référence) | 55 | 44 | 0.53 | 0.87 |
| 30, 10 | 118 | 44 | 0.53 | 0.80 |
| 150, 30 | 22 | 34 | 0.67 | 0.87 |

**Une question ratée : quel morceau la recherche a-t-elle
rendu à la place, et pourquoi selon vous ?**

Question : « Le moteur de la presse est brûlant,
faut-il l'arrêter ? »

La recherche n'a pas retrouvé le passage attendu parmi
les trois premiers résultats.

Une explication possible est que le modèle d'embedding
n'a pas suffisamment rapproché le terme « brûlant »
des notions de surchauffe et de température excessive.

Le morceau retourné à la place reste à identifier.

## 4. Décision : l'ADR 007 « taille des morceaux »

Copiez `docs/adr/000-modele.md` en `docs/adr/007-taille-des-morceaux.md` et remplissez-le avec **vos** mesures.

## 5. Questions de compréhension

### 1. Pourquoi `extraire_incident` reçoit-elle le LLM en paramètre ? Que se passerait-il dans la CI de GitHub sinon ?

Le LLM est passé en paramètre pour appliquer le principe
d'injection de dépendance. Cela permet d'utiliser le véritable
modèle Ollama en production et un faux LLM pendant les tests
unitaires.

Sans cette approche, les tests appelleraient directement
Ollama. Dans la CI de GitHub, ils risqueraient d'échouer,
car le serveur Ollama et les modèles ne sont pas installés.

Cette approche rend les tests rapides, indépendants
et reproductibles.

### 2. Votre test `test_une_reponse_invalide_est_renvoyee_une_fois_avec_l_erreur` passe. Prouve-t-il que le vrai modèle corrige ses erreurs ?

Non. Ce test utilise un faux LLM dont les réponses sont
définies à l'avance.

Il vérifie uniquement que notre fonction détecte une
réponse invalide, ajoute le message d'erreur à la consigne
et effectue une deuxième tentative.

Il ne garantit pas que le véritable LLM sera capable
de corriger ses erreurs. Pour le vérifier, il faut
réaliser des expérimentations avec le vrai modèle.

### 3. Pourquoi faut-il le même modèle d'embedding pour l'index et pour les questions ?

Chaque modèle d'embedding possède son propre espace
vectoriel et sa propre représentation du sens des textes.

Il faut donc utiliser le même modèle pour transformer
les documents et les questions afin que leurs vecteurs
soient comparables.

Avec deux modèles différents, les dimensions pourraient
être incompatibles ou les scores de similarité cosinus
pourraient perdre leur signification, même si les
dimensions sont identiques.

### 4. Un score de 0,40 entre une question et un morceau : est-ce une bonne correspondance ?

Pas nécessairement. Un score de 0,40 indique une
certaine proximité sémantique, mais ne suffit pas
pour déterminer si le passage est pertinent.

Il faut comparer ce score avec ceux des autres morceaux,
tenir compte du modèle utilisé et vérifier le contenu
du passage retrouvé.

Il n'existe pas de seuil universel permettant de garantir
qu'une correspondance est bonne.

Dans notre expérimentation, certains passages ayant
des scores supérieurs à 0,55 étaient pourtant inadaptés
à la question posée.

## 6. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?) :

…

## 7. Ce qui reste flou

…
