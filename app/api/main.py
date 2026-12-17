"""
API REST de prédiction — Jour 4, activités 4.2 et 4.3.

Lancement (depuis le dossier app/, après python train_model.py) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
from __future__ import annotations
import json
import logging
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from .schemas import PredictionInput, PredictionOutput

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "model.joblib"
META_PATH = BASE / "models" / "model.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="API — polarité d'un avis client (projet B)", version="1.0.0")

# Le modèle est chargé UNE fois au démarrage ; s'il est absent, l'API démarre quand même (/health le signale).
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {"model_version": "absent"}


@app.get("/health")
def health() -> dict:
    """Fourni : état du service."""
    return {"status": "ok", "model_loaded": model is not None, "model_version": meta.get("model_version")}


# TODO 4.3.a 
def modele_disponible():
    if model is None:
        raise HTTPException(status_code=503,detail="Modèle non chargé: lancez d'abord python train_model.py")
@app.exception_handler(Exception)
async def erreur_interne(request:Request,exc:Exception):
    log.exception("Erreur interne",exc_info=exc)
    return JSONResponse(status_code=500,content={"detail":"Erreur interne du serveur"})


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput) -> PredictionOutput:
    # TODO 4.2.b — Construire l'entrée du modèle, prédire, appliquer le seuil, renvoyer PredictionOutput.
    # TODO 4.2.c — Ajouter les avertissements métier (voir le document de TP).
    modele_disponible()
    proba = model.predict_proba([payload.text])[0, 1]
    seuil = meta["decision_threshold"]
    sentiment = "positive" if proba >= seuil else "negative"
    warnings = []
    if len(payload.text.split()) < 4:
        warnings.append("prédiction peu fiable")
    if 0.4 <= proba <= 0.6:
        warnings.append("avis ambigu")

    return PredictionOutput(sentiment=sentiment, positive_probability=float(proba),
                            model_version=meta["model_version"], warnings=warnings)


#Complémentaire C4.1 — fiche du modèle