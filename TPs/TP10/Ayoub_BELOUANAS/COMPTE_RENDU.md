# Compte rendu · TP10 : MaintAI 1.0, mesuré, expliqué, documenté

**Groupe :** …  ·  **Membres :** Ayoub BELOUANAS  ·  **Date :** 21/12/2026

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP10.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).
> Quand une partie demande une **prédiction**, écrivez-la **avant** d'exécuter, et ne la corrigez pas ensuite.

---

## 1. Mise en place (dans `TP/TP10`)

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
27 failed, 106 passed, 4 warnings in 35.13s
```

## 2. Sprint 1 : mesurer, puis choisir le seuil par le coût

**Prédiction.** Avec une panne ratée à 10 000 DH et une fausse alerte à 1 500 DH, le seuil le moins cher sera-t-il plus haut ou plus bas que 0,3 ? Pourquoi ?

-> Je prévois que le seuil le moins cher sera inférieur à 0,3, car une panne non détectée coûte 10 000 DH, alors qu'une fausse alerte coûte seulement 1 500 DH. Un seuil plus bas devrait permettre de détecter davantage de pannes et de réduire le coût total, même si le nombre de fausses alertes augmente.

Le seuil théorique est :

$$
\frac{1500}{10000+1500}\approx 0,1304
$$

Vos fonctions `matrice_confusion`, `metriques`, `cout`, `meilleur_seuil` et `seuil_theorique` :

```python
def matrice_confusion(y_vrai, proba, seuil: float) -> dict:
    """Les quatre cases : vrais positifs, faux positifs, faux négatifs, vrais négatifs."""
    # TP10 · sprint 1 : une alerte, c'est p >= seuil.
    vp = fp = fn = vn = 0

    for y, p in zip(y_vrai, proba):
        alerte = p >= seuil

        if alerte and y == 1:
            vp += 1
        elif alerte and y == 0:
            fp += 1
        elif not alerte and y == 1:
            fn += 1
        else:
            vn += 1

    return {"vp": vp, "fp": fp, "fn": fn, "vn": vn}
    


def metriques(m: dict) -> dict:
    """Rappel, précision et F1 à partir de la matrice ; 0 quand la division est impossible."""
    # TP10 · sprint 1 :
    vp = m["vp"]
    fp = m["fp"]
    fn = m["fn"]

    rappel = vp / (vp + fn) if vp + fn > 0 else 0.0
    precision = vp / (vp + fp) if vp + fp > 0 else 0.0

    f1 = (
        2 * rappel * precision / (rappel + precision)
        if rappel + precision > 0
        else 0.0
    )

    return {
        "rappel": round(rappel, 3),
        "precision": round(precision, 3),
        "f1": round(f1, 3),
    }


def cout(m: dict, cout_panne: float, cout_alerte: float) -> float:
    """Une panne ratée coûte cout_panne ; une fausse alerte coûte cout_alerte."""
    return m["fn"] * cout_panne + m["fp"] * cout_alerte


def meilleur_seuil(lignes: list[dict]) -> dict:
    """Le seuil de plus faible coût ; à coût égal, le plus haut (moins d'alertes)."""
    # TP10 · sprint 1 : min(lignes, key=...) avec une clé qui trie d'abord par coût, puis par seuil décroissant
    return min(lignes, key=lambda ligne: (ligne["cout"], -ligne["seuil"]))


def seuil_theorique(cout_panne: float, cout_alerte: float) -> float:
    """Le seuil qui minimise le coût si les probabilités du modèle sont justes (bien calibrées)."""
    # TP10 · sprint 1 : alerter vaut la peine quand p × cout_panne > (1 - p) × cout_alerte. Résolvez pour p.
    return cout_alerte / (cout_panne + cout_alerte)
```

Sortie de `python -m maintai.evaluation` :

```
seuil   VP   FP   FN   VN  rappel précision     F1   coût (DH)
  0.05  132  229    4  635   0.971     0.366  0.531     383,500
  0.10  125  163   11  701   0.919     0.434  0.590     354,500
  0.15  119  119   17  745   0.875     0.500  0.636     348,500  <- le moins cher
  0.20  114   96   22  768   0.838     0.543  0.659     364,000
  0.25  108   78   28  786   0.794     0.581  0.671     397,000
  0.30  102   62   34  802   0.750     0.622  0.680     433,000
  0.35   98   53   38  811   0.721     0.649  0.683     459,500
  0.40   93   47   43  817   0.684     0.664  0.674     500,500
  0.45   87   37   49  827   0.640     0.702  0.669     545,500
  0.50   78   28   58  836   0.574     0.736  0.645     622,000
  0.55   72   22   64  842   0.529     0.766  0.626     673,000
  0.60   65   18   71  846   0.478     0.783  0.594     737,000
  0.65   62   15   74  849   0.456     0.805  0.582     762,500
  0.70   55   10   81  854   0.404     0.846  0.547     825,000
  0.75   49    5   87  859   0.360     0.907  0.516     877,500
  0.80   37    4   99  860   0.272     0.902  0.418     996,000
  0.85   33    2  103  862   0.243     0.943  0.386   1,033,000
  0.90   22    1  114  863   0.162     0.957  0.277   1,141,500
  0.95   13    0  123  864   0.096     1.000  0.174   1,230,000
Seuil théorique : 0.130 ; seuil mesuré le moins cher : 0.15
Pour l'adopter : python -m maintai.train --threshold 0.15
```

| | Seuil 0,3 (avant) | Meilleur F1 | Le moins cher |
|---|---|---|---|
| seuil | 0,30 | 0,35 | 0,15 |
| rappel / précision | 0,750 / 0,622 | 0,721 / 0,649 | 0,875 / 0,500 |
| coût pour 1 000 relevés (DH) | 433 000 | 459 500 | 348 500 |

Pourquoi le seuil du meilleur F1 n'est-il pas le moins cher ?

-> Le F1 accorde une importance égale au rappel et à la précision, sans prendre en compte le coût des erreurs. Dans MaintAI, une panne ratée coûte 10 000 DH, contre seulement 1 500 DH pour une fausse alerte.

Le seuil de 0,15 réduit le nombre de pannes ratées de 38 à 17 par rapport au meilleur F1. Malgré l'augmentation des fausses alertes, le coût total diminue de 111 000 DH.

## 3. Sprint 2 : expliquer le modèle

Sortie de `python -m maintai.explain` :

```
{'temperature_c': 1.37, 'vibration_mm_s': 2.164, 'load_pct': 1.248, 'runtime_hours': 0.718}
Importance par permutation (baisse de l'average precision) : {'temperature_c': 0.171, 'vibration_mm_s': 0.519, 'load_pct': 0.162, 'runtime_hours': 0.055}
Relevé : {'temperature_c': 72.5, 'vibration_mm_s': 6.1, 'load_pct': 85.0, 'runtime_hours': 15000}
  base (relevé moyen) : -3.728
  vibration_mm_s   +3.125
  temperature_c    +1.733
  load_pct         +1.313
  runtime_hours    +0.619
  logit = +3.062  ->  probabilité 0.9553
  le modèle donne : 0.9553
```

L'ordre des variables (coefficients, puis permutation) est-il le même ? Est-il celui que vous attendiez en lisant `maintai/dataset.py` ?

-> Oui, les deux méthodes donnent le même classement : vibration, température, charge et durée de fonctionnement. La vibration et la température occupent les deux premières positions, comme prévu. Cependant, la charge est plus importante que la durée de fonctionnement, contrairement à ma prédiction initiale.

Vos fonctions `importance_globale`, `contributions` et la route `/v1/explain` :

```python
def importance_globale(model) -> dict:
    """Le coefficient de chaque variable standardisée : l'effet d'un écart-type sur le logit."""
    # TP10 · sprint 2 : le classifieur est model.named_steps["clf"] ; ses coefficients sont dans clf.coef_[0],
    clf = model.named_steps["clf"]
    coefficients = clf.coef_[0]

    return {
        variable: round(float(coefficient), 3)
        for variable, coefficient in zip(FEATURES, coefficients)
    }

def contributions(model, releve: dict) -> dict:
    """Valeurs SHAP exactes d'un relevé, sur l'échelle du logit."""
    # TP10 · sprint 2 :
    clf = model.named_steps["clf"]
    scale = model.named_steps["scale"]

    # Standardiser les valeurs du relevé.
    donnees = pd.DataFrame([releve])[FEATURES]
    z = scale.transform(donnees)[0]

    # Calculer la contribution de chaque variable.
    valeurs = {
        variable: float(coefficient * valeur)
        for variable, coefficient, valeur in zip(FEATURES, clf.coef_[0], z)
    }

    # Calculer le logit et la probabilité de panne.
    base = float(clf.intercept_[0])
    logit = base + sum(valeurs.values())
    probabilite = 1 / (1 + math.exp(-logit))

    # Trier les contributions par valeur absolue décroissante.
    valeurs_triees = dict(
        sorted(valeurs.items(), key=lambda item: abs(item[1]), reverse=True)
    )

    return {
        "base": round(base, 3),
        "contributions": {
            variable: round(valeur, 3)
            for variable, valeur in valeurs_triees.items()
        },
        "logit": round(logit, 3),
        "probabilite": round(probabilite, 4),
    }
```

Un relevé de votre choix envoyé à `/v1/explain` (dans `/docs`), et ce que vous diriez au chef d'équipe en une phrase :

```
{
  "probabilite": 0.9553,
  "base": -3.728,
  "contributions": {
    "vibration_mm_s": 3.125,
    "temperature_c": 1.733,
    "load_pct": 1.313,
    "runtime_hours": 0.619
  }
}
```

-> Le modèle estime le risque de panne à 95,53 %, principalement en raison des vibrations élevées, suivies de la température et de la charge de la machine. Une inspection est recommandée.

## 4. Sprint 3 : tester le comportement, documenter, livrer

Vos tests de `tests/test_comportement.py` :

```python
7 passed, 2 warnings in 18.39s
```

Classez les fichiers de `tests/` par niveau (un fichier peut apparaître deux fois) :

| Niveau | Fichiers |
|---|---|
| données (colonnes attendues, fichier refusé, découpage stratifié) | `test_data.py` |
| modèle (meilleur que la baseline, qualité minimale, direction, invariance, explications) | `test_train.py`, `test_evaluation.py`, `test_comportement.py`, `test_explain.py`, `test_monitoring.py` |
| API (une requête HTTP, son code et sa réponse : 200, 401, 403, 422, 503) | `test_api.py`, `test_security.py`, `test_assistant_api.py`, `test_explain_api.py`, `test_monitoring.py` |
| client et interface (le client Python, l'application Streamlit) | `test_client.py`, `test_ui.py`, `test_cli.py` |
| RAG et LLM (recherche, réponses citées, injections, avec un faux LLM) | `test_rag.py`, `test_llm.py`, `test_answer.py`, `test_securite_rag.py`, `test_assistant_api.py` |
| livraison (paquet, Docker, CI, fiche du modèle) | `test_package.py`, `test_docker.py`, `test_ci.py`, `test_model_card.py`, `test_tracking.py` |

La fiche `docs/model_card.md` est remplie (`tests/test_model_card.py` passe) : oui .
```
5 passed in 0.06s
```

Le tag `v1.0.0` et l'image publiée sur `ghcr.io` (lien) :

…

## 5. Décision : l'ADR 009 « le seuil par le coût »

Copiez `docs/adr/000-modele.md` en `docs/adr/009-seuil-par-le-cout.md`. Les coûts retenus, le seuil choisi, ce qu'il coûte et ce qu'il change pour l'atelier (nombre d'alertes, pannes encore ratées).

## 6. Questions de compréhension

1. Le modèle a une exactitude de 0,864, exactement comme la méthode qui ne prédit jamais de panne. Est-il inutile ?

-> Non. L'exactitude est trompeuse lorsque les classes sont déséquilibrées. La baseline ne détecte aucune panne, alors que notre modèle en détecte 119 sur 136, soit un rappel de 87,5 %. Malgré leur exactitude identique, MaintAI détecte la majorité des pannes.

2. Un collègue propose le seuil 0,5 « parce que c'est le milieu ». Que lui répondez-vous, chiffres à l'appui ?

| Critère | Seuil 0,50 | Seuil 0,15 |
|---|---:|---:|
| Rappel | 57,4 % | 87,5 % |
| Précision | 73,6 % | 50,0 % |
| Pannes ratées | 58 | 17 |
| Fausses alertes | 28 | 119 |
| Coût total | 622 000 DH | 348 500 DH |

-> Le seuil de 0,15 permet une économie de 273 500 DH, soit environ 44 %, pour 1 000 relevés.

3. Pour ce modèle, base + contributions = logit. Pourquoi ce calcul exact ne marcherait-il pas tel quel pour une forêt aléatoire ?

-> La régression logistique utilise une combinaison linéaire des variables standardisées. Chaque contribution peut donc être calculée exactement en multipliant le coefficient par la valeur standardisée.

Une forêt aléatoire utilise plusieurs arbres de décision et des relations non linéaires entre les variables. Il faudrait employer une méthode adaptée, comme TreeSHAP.

4. Un test de comportement échoue après un nouvel entraînement, alors que tous les tests unitaires passent. Que s'est-il probablement passé ?

-> Le code fonctionne correctement, mais le modèle a appris un comportement différent. Il peut avoir perdu en qualité, être devenu trop sensible à certaines variables ou ne plus respecter les critères métier. Il faut comparer les données, les paramètres et les performances des deux entraînements avant de livrer le nouveau modèle.

## 7. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?), tag :

…

## 8. Ce qui reste flou

…
