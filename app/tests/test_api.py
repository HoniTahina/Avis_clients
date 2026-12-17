"""
Tests automatisés de l'API — Jour 4, activité 4.5.

Lancement (depuis app/, après python train_model.py) :
    pytest -q
TestClient appelle l'API sans lancer de serveur.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app, model

client = TestClient(app)
avec_modele = pytest.mark.skipif(model is None, reason="modèle absent : lancez python train_model.py")

EXEMPLE = {"text": "Great product, works exactly as described. Fast delivery."}


def test_health():
    """Fourni."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# TODO 4.5.a — Test d'une prédiction valide : statut 200, format de la réponse, bornes de la valeur prédite.
@avec_modele
def test_prediction_valide():

    response = client.post(
        "/predict",
        json={
            "text": "This product is amazing! I highly recommend it."
        }
    )

    assert response.status_code == 200

    resultat = response.json()

    # Vérification des champs obligatoires
    assert "sentiment" in resultat
    assert "positive_probability" in resultat
    assert "model_version" in resultat
    assert "warnings" in resultat

    # Vérification des valeurs
    assert resultat["sentiment"] in ["positive", "negative"]

    assert 0 <= resultat["positive_probability"] <= 1

    assert isinstance(resultat["model_version"], str)

    assert isinstance(resultat["warnings"], list)

# TODO 4.5.b — Test d'une valeur hors bornes -> 422.
@pytest.mark.parametrize(
    "texte",
    [
        "ok",
        "a" * 5001,
        " " * 10
    ],
    ids=[
        "texte_trop_court",
        "texte_trop_long",
        "texte_vide"
    ]
)
def test_valeurs_hors_bornes(texte):

    response = client.post(
        "/predict",
        json={"text": texte}
    )

    assert response.status_code == 422

    assert "detail" in response.json()
# TODO 4.5.c — Test d'un champ manquant -> 422.
def test_champ_manquant():

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422

    erreurs = response.json()["detail"]

    assert any(
        erreur["type"] == "missing"
        and erreur["loc"] == ["body", "text"]
        for erreur in erreurs
    )
# TODO 4.5.d — Test d'un champ en trop -> 422.
def test_champ_supplementaire():

    response = client.post(
        "/predict",
        json={
            "text": "Great product, fast delivery!",
            "label": 1
        }
    )

    assert response.status_code == 422

    erreurs = response.json()["detail"]

    assert any(
        erreur["type"] == "extra_forbidden"
        and erreur["loc"] == ["body", "label"]
        for erreur in erreurs
    )
# TODO 4.5.e — Test de cohérence métier (voir le document de TP).
@avec_modele
def test_avis_positif():

    response = client.post(
        "/predict",
        json={
            "text": "This product is amazing! I highly recommend it."
        }
    )

    assert response.status_code == 200

    resultat = response.json()

    assert resultat["sentiment"] == "positive"

    assert resultat["positive_probability"] >= 0.5

@avec_modele
def test_avis_negatif():

    response = client.post(
        "/predict",
        json={
            "text": "Very bad quality, I regret buying it."
        }
    )

    assert response.status_code == 200

    resultat = response.json()

    assert resultat["sentiment"] == "negative"

    assert resultat["positive_probability"] < 0.5

@avec_modele
def test_avertissement_texte_court():

    response = client.post(
        "/predict",
        json={"text": "Great"}
    )

    assert response.status_code == 200

    resultat = response.json()

    assert "prédiction peu fiable" in resultat["warnings"]
