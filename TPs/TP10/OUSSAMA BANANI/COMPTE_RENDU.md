# Compte rendu · TP10 : MaintAI 1.0, mesuré, expliqué, documenté

**Groupe :** G2 · **Membres :** Aymene Essifi, Osama Banani · **Date :** 21/12/2026

> Les prédictions sont rédigées avant les sorties correspondantes. Les résultats ci-dessous sont ceux obtenus localement avec le jeu synthétique par défaut (5 000 relevés, graine 42). Les opérations GitHub non réalisées sont signalées comme telles.

---

## 1. Mise en place (dans `TP/TP10`)

Le polycopié annonce pour le starter avant correction : 27 échecs et 106 tests réussis. L'exécution initiale locale a été interrompue avant sa dernière ligne (la suite était encore en cours après 120 secondes) ; cette valeur est donc une référence du polycopié, pas un résultat local mesuré.

Après implémentation et documentation :

```
134 passed, 2 warnings in 112.53s
```

Le lint `python -m ruff check maintai tests` termine par `All checks passed!`.

Le jeu par défaut a été généré puis entraîné :

```
5000 relevés écrits dans data/sensors.csv (taux de panne : 13.6%)
{
  "model": {
    "accuracy": 0.864,
    "recall": 0.875,
    "precision": 0.5,
    "threshold": 0.15
  },
  "baseline": {
    "accuracy": 0.864,
    "recall": 0.0
  },
  "n_train": 4000,
  "n_test": 1000
}
```

## 2. Sprint 1 : mesurer, puis choisir le seuil par le coût

**Prédiction (avant mesure).** Le seuil le moins cher sera plus bas que 0,30 : une panne ratée coûte 10 000 DH, soit bien davantage qu'une fausse alerte à 1 500 DH. Le coût métier favorise donc le rappel et accepte davantage d'alertes.

Implémentation des fonctions de mesure :

```python
def matrice_confusion(y_vrai, proba, seuil):
    vp = fp = fn = vn = 0
    for vrai, p in zip(y_vrai, proba):
        alerte = p >= seuil
        if alerte and vrai == 1:
            vp += 1
        elif alerte:
            fp += 1
        elif vrai == 1:
            fn += 1
        else:
            vn += 1
    return {"vp": vp, "fp": fp, "fn": fn, "vn": vn}

def metriques(m):
    rappel = m["vp"] / (m["vp"] + m["fn"]) if m["vp"] + m["fn"] else 0.0
    precision = m["vp"] / (m["vp"] + m["fp"]) if m["vp"] + m["fp"] else 0.0
    f1 = 2 * rappel * precision / (rappel + precision) if rappel + precision else 0.0
    return {"rappel": round(rappel, 3), "precision": round(precision, 3),
            "f1": round(f1, 3)}

def cout(m, cout_panne, cout_alerte):
    return m["fn"] * cout_panne + m["fp"] * cout_alerte

def meilleur_seuil(lignes):
    return min(lignes, key=lambda ligne: (ligne["cout"], -ligne["seuil"]))

def seuil_theorique(cout_panne, cout_alerte):
    return cout_alerte / (cout_panne + cout_alerte)
```

Sortie de `python -m maintai.evaluation --cout-panne 10000 --cout-alerte 1500` (coûts en DH pour les 1 000 relevés de test) :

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

| Mesure | Seuil 0,30 (avant) | Meilleur F1 | Le moins cher |
|---|---:|---:|---:|
| Seuil | 0,30 | 0,35 | 0,15 |
| Rappel / précision | 0,750 / 0,622 | 0,721 / 0,649 | 0,875 / 0,500 |
| F1 | 0,680 | 0,683 | 0,636 |
| Coût pour 1 000 relevés (DH) | 433 000 | 459 500 | 348 500 |

Le meilleur F1 n'est pas le seuil le moins cher, car F1 équilibre rappel et précision sans pondérer les erreurs selon leur coût. Ici, manquer une panne coûte 6,67 fois plus cher qu'une fausse alerte. Le seuil de 0,15 détecte davantage de pannes et accepte plus de fausses alertes.

**Décision :** l'ADR 009 retient le seuil 0,15. Sur le jeu testé, cela fait 238 alertes au total (119 vraies, 119 fausses), laisse 17 pannes manquées et économise 84 500 DH par rapport au seuil 0,30. Ce sont des coûts hypothétiques appliqués à un jeu synthétique, pas une facture réelle.

## 3. Sprint 2 : expliquer le modèle

**Prédiction (avant mesure).** En lisant les coefficients du générateur de données, je m'attends à ce que la vibration soit la variable la plus importante, puis la température, la charge et enfin les heures. C'est l'ordre attendu compte tenu de l'échelle et du poids appliqué à chaque variable dans le calcul du risque.

Sortie de `python -m maintai.explain` :

```
Coefficients (effet d'un écart-type sur le logit) :
{'temperature_c': 1.37, 'vibration_mm_s': 2.164, 'load_pct': 1.248, 'runtime_hours': 0.718}
Importance par permutation (baisse de l'average precision) :
{'temperature_c': 0.171, 'vibration_mm_s': 0.519, 'load_pct': 0.162, 'runtime_hours': 0.055}
Relevé : {'temperature_c': 72.5, 'vibration_mm_s': 6.1, 'load_pct': 85.0, 'runtime_hours': 15000}
  base (relevé moyen) : -3.728
  vibration_mm_s   +3.125
  temperature_c    +1.733
  load_pct         +1.313
  runtime_hours    +0.619
  logit = +3.062  ->  probabilité 0.9553
  le modèle donne : 0.9553
```

L'ordre des variables est le même pour les coefficients et la permutation : vibration, température, charge, heures. Il correspond à la prédiction. Ces explications décrivent le comportement statistique du modèle, pas les causes physiques d'une panne.

Les fonctions d'explication et la route :

```python
def importance_globale(model):
    coefficients = model.named_steps["clf"].coef_[0]
    return {f: round(float(v), 3) for f, v in zip(FEATURES, coefficients)}

def contributions(model, releve):
    clf = model.named_steps["clf"]
    z = model.named_steps["scale"].transform(pd.DataFrame([releve])[FEATURES])[0]
    values = {f: float(coef * value)
              for f, coef, value in zip(FEATURES, clf.coef_[0], z)}
    base = float(clf.intercept_[0])
    logit = base + sum(values.values())
    return {
        "base": round(base, 3),
        "contributions": {
            f: round(v, 3)
            for f, v in sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)
        },
        "logit": round(logit, 3),
        "probabilite": round(1 / (1 + math.exp(-logit)), 4),
    }

@router.post("/explain", response_model=ExplicationOut)
def explain(reading: SensorReading) -> ExplicationOut:
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé : lancez python -m maintai.train")
    return ExplicationOut(**contributions(predictor.model, reading.model_dump()))
```

Exemple pour `72,5 °C`, `6,1 mm/s`, `85 %`, `15 000 h` : la sortie de l'explication est une probabilité de panne de 0,9553, avec base -3,728 et contributions respectives +3,125, +1,733, +1,313 et +0,619.

Requête HTTP locale (`POST /v1/explain`, même corps que dans `/docs`) :

```json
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

**Au chef d'équipe :** « Ce relevé est fortement signalé (95,53 %), principalement par la vibration, puis la température et la charge ; il faut faire vérifier la machine selon les procédures d'atelier. »

## 4. Sprint 3 : tester le comportement, documenter, livrer

Les tests de comportement :

```python
@pytest.mark.parametrize("variable", FEATURES)
def test_plus_d_usure_ne_fait_jamais_baisser_le_risque(model, variable):
    releve_use = {**NORMAL, variable: NORMAL[variable] + HAUSSES[variable]}
    assert proba(model, releve_use) > proba(model, NORMAL)

def test_l_ordre_des_champs_ne_change_rien(model):
    releve_inverse = dict(reversed(list(NORMAL.items())))
    assert proba(model, releve_inverse) == pytest.approx(proba(model, NORMAL))

def test_une_machine_tres_usee_declenche_une_alerte(model):
    tres_usee = {
        "temperature_c": 85.0, "vibration_mm_s": 9.0,
        "load_pct": 95.0, "runtime_hours": 19000,
    }
    assert proba(model, tres_usee) >= get_settings().threshold
```

Classement des fichiers de `tests/` par niveau (certains couvrent plusieurs couches) :

| Niveau | Fichiers |
|---|---|
| Données | `test_data.py`, `test_monitoring.py` |
| Modèle | `test_train.py`, `test_tracking.py`, `test_evaluation.py`, `test_explain.py`, `test_comportement.py` |
| API | `test_api.py`, `test_security.py`, `test_assistant_api.py`, `test_explain_api.py` |
| Client et interface | `test_client.py`, `test_ui.py`, `test_cli.py` |
| RAG et LLM | `test_rag.py`, `test_answer.py`, `test_llm.py`, `test_securite_rag.py` |
| Livraison | `test_package.py`, `test_docker.py`, `test_ci.py`, `test_model_card.py` |

La fiche [docs/model_card.md](docs/model_card.md) est remplie : **oui**. Les tests de fiche passent.

**Tag `v1.0.0` et image GHCR :** pas encore publiés. Le workflow TP10 publiera l'image quand le tag `v1.0.0` sera poussé ; attendre la vérification de la CI avant de créer ce tag.

## 5. Décision : ADR 009 « le seuil par le coût »

L'ADR complet est dans [docs/adr/009-seuil-par-le-cout.md](docs/adr/009-seuil-par-le-cout.md). Il retient les coûts hypothétiques de 10 000 DH par panne manquée et 1 500 DH par fausse alerte, et le seuil 0,15 trouvé par balayage. Sur le test, le coût est de 348 500 DH pour 1 000 relevés, avec 238 alertes et 17 pannes manquées. Comparé à 0,30, le seuil fait 74 alertes supplémentaires mais évite 17 pannes manquées et baisse le coût estimé de 84 500 DH.

## 6. Questions de compréhension

1. **L'exactitude de 0,864 rend-elle le modèle inutile ?** Non. Les pannes sont rares (13,6 %) : le modèle « jamais de panne » obtient 0,864 d'exactitude sans détecter une seule panne (rappel 0). À 0,15, MaintAI détecte 119 des 136 pannes de test (rappel 0,875). L'exactitude seule masque donc la classe d'intérêt.
2. **Pourquoi pas le seuil 0,5 « parce que c'est le milieu » ?** Un seuil n'a pas de raison métier d'être 0,5. À 0,5, on manque 58 pannes et fait 28 fausses alertes, coûtant 622 000 DH sur 1 000 relevés. À 0,15, on manque 17 pannes, fait 119 fausses alertes et estime 348 500 DH. La réduction des pannes manquées vaut ici le coût des inspections en plus.
3. **Pourquoi base + contributions ne s'applique pas tel quel à une forêt aléatoire ?** Cette égalité additive exacte utilise la forme linéaire du logit d'une régression logistique standardisée. Une forêt combine des décisions par arbres et agrège leurs prédictions : il n'existe pas un unique intercept et un coefficient par variable dont la somme redonne naturellement cette sortie. Il faut une méthode d'explication adaptée, telle que TreeSHAP, avec ses propres hypothèses.
4. **Pourquoi un test de comportement peut-il échouer après réentraînement quand les tests unitaires passent ?** Les tests unitaires vérifient les fonctions indépendamment ; le test comportemental vérifie une propriété du modèle entraîné. Un changement de données, de graine, de découpage, de dépendances, de paramètres ou de seuil peut modifier les métriques et les prédictions. Il faut reproduire l'entraînement et examiner les données, le modèle et la propriété testée, plutôt que d'affaiblir immédiatement le test.

## 7. Le rendu Git

Branche cible : `main`, dossier `tp/tp10`. Le projet complet est publié dans ce dossier. Le workflow TP10 se déclenche à chaque push ; consulter [GitHub Actions](https://github.com/mouna823/Pr-diction-de-retard-de-livraison/actions) pour vérifier le dernier résultat. Pas de pull request ouverte (push direct sur `main`). Le tag `v1.0.0` et l'image GHCR restent à publier après validation de la CI.

## 8. Ce qui reste flou

À valider avant déploiement réel : les coûts DH avec l'équipe d'atelier, la calibration sur des incidents réels, la stratégie de suivi de dérive et les conditions de réentraînement. Le test local ne remplace pas l'essai sur une machine propre avec Docker Compose, ni la répétition de démonstration de 8 minutes. La valeur de coût utilisée ici reste une hypothèse pédagogique.
