"""
Entraînement et sérialisation du modèle de production (Jour 4, activité 4.1).

Usage (depuis le dossier app/, environnement activé) :
    python train_model.py
Produit :
    models/model.joblib   le Pipeline COMPLET (préparation + modèle) : l'API lui donne des données BRUTES
    models/model.json     la fiche du modèle (version, données, métriques de test, seuil...)
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from api.features import nettoyer

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "processed").is_dir())
DATA = ROOT / "data" / "processed"
MODELS = HERE / "models"
SEED = 42
MODEL_VERSION = "1.0.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def main() -> None:
    # TODO 4.1.a — Charger les données du projet avec un chemin relatif à DATA.
    fichier = DATA / "projet_B"/"amazon_reviews_30k.csv"
    df= pd.read_csv(fichier)
    X=df["title"].fillna("")+". " + df["content"].fillna("")
    y=df["label"]
    print("Nombre d'avis:",len(X))
    print(y.value_counts())

    # TODO 4.1.b — Reproduire EXACTEMENT le découpage du J3 (développement / test).
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=SEED)

    X_dev = pd.concat([X_train, X_val])
    y_dev = pd.concat([y_train, y_val])

    print("Train :", len(X_train))
    print("Validation :", len(X_val))
    print("Test :", len(X_test))
    print("Développement :", len(X_dev))
    

    # TODO 4.1.c — Construire le Pipeline COMPLET avec le modèle optimisé du J3 (et choisir le seuil hors-échantillon).
    modele = Pipeline([("tfidf",TfidfVectorizer(preprocessor=nettoyer,ngram_range=(1,2),min_df=3,
    sublinear_tf=True)),("model",LogisticRegression(C=8,max_iter=2000))])
    seuil=0.5
    print(modele)
    print("seuil retenu :", seuil)

    # TODO 4.1.d — Entraîner sur le jeu de développement et évaluer UNE fois sur le test.
    modele.fit(X_dev, y_dev)
    proba_test = modele.predict_proba(X_test)[:, 1]
    y_pred = (proba_test >= seuil).astype(int)
    metriques = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba_test), 4)}
    print(metriques)
    # TODO 4.1.e — Sérialiser le Pipeline dans models/model.joblib et écrire la fiche models/model.json.
    
    MODELS.mkdir(exist_ok=True)
    joblib.dump(modele, MODELS / "model.joblib", compress=3)
    fiche = {
        "model_name": "TF-IDF + Regression logistique",
        "model_version": MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "random_state": SEED,
        "training_data": fichier.relative_to(ROOT).as_posix(),
        "training_data_sha256": sha256(fichier),
        "features": ["text"],
        "decision_threshold": seuil,
        "test_metrics": metriques,
        "limits": ["Avis en anglais uniquement","Ne detecte pas les faux avis"]}

    (MODELS / "model.json").write_text(json.dumps(fiche, indent=2, ensure_ascii=False),encoding="utf-8")
    print("Modele sauvegarde")
    print("Fiche du modele creee")

if __name__ == "__main__":
    main()
