
# Analyse des avis clients — Projet B
## Présentation du projet

Notre projet consiste à analyser automatiquement les avis clients afin de déterminer s'ils sont positifs ou négatifs.
Après avoir comparé plusieurs modèles, nous avons retenu la régression logistique associée à TF-IDF pour ses performances, sa simplicité et son interprétabilité.

## Structure du projet

- `data/` : données utilisées.
- `notebooks/` : notebooks des jours 1, 2 et 3.
- `outputs/` : résultats obtenus.
- `models/` : modèle optimisé du Jour 3.
- `app/` : entraînement du modèle, API et interface Streamlit.
- `app/tests/` : tests automatisés.
- `Preuve J4/` : captures des tests de l'API.

## Lancement de l'application

### Entraînement du modèle

```powershell
cd app
python train_model.py
```

Cette commande génère le modèle `model.joblib` et sa fiche `model.json`.

### Lancement de l'API

```powershell
python -m uvicorn api.main:app --reload``

Documentation : http://127.0.0.1:8000/docs

### Lancement de Streamlit

Dans un deuxième terminal, avec l'environnement virtuel activé et depuis le dossier `app/` :

```powershell
python -m streamlit run webapp/app.py
```

Interface : http://localhost:8501

### Tests automatisés

Depuis le dossier `app/` :

```powershell
pytest -q
```

## Exemple de requête API

```powershell
curl.exe --% -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\":\"Great product, fast delivery!\"}"
```

Réponse obtenue :

```json
{
    "sentiment": "positive",
    "positive_probability": 0.9979932283235172,
    "model_version": "1.0.0",
    "warnings": []
}
```

## Performances du modèle

| Métrique | Résultat |
|---|---:|
| Accuracy | 0.9028 |
| Precision | 0.9073 |
| Recall | 0.8973 |
| F1-score | 0.9023 |
| ROC AUC | 0.9653 |

Le modèle arrive à classer correctement environ 90 % des avis du jeu de test.

## Limites

Le modèle est entraîné sur des avis en anglais. Il peut avoir des difficultés à comprendre certaines négations, les avis ambigus ou les commentaires ironiques. Il ne permet pas de détecter les faux avis.

## Auteurs
- HONI-RIKA Tahina
- Houda Ouadah


