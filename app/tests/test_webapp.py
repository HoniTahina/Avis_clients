"""
Test de l'interface Streamlit sans navigateur
(streamlit.testing.v1.AppTest) — Jour 4, étape 4.5.f (bonus).

Cas testé : l'API n'est pas joignable -> l'interface
affiche un message clair et ne plante pas.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "webapp" / "app.py")


# 4.5.f — Vérifier le comportement lorsque l'API est arrêtée
def test_webapp_api_arretee(monkeypatch):

    # Simuler une API injoignable
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")

    # Exécuter l'interface sans navigateur
    at = AppTest.from_file(APP, default_timeout=30).run()

    # Vérifier que l'application ne plante pas
    assert not at.exception

    # Vérifier la présence du message d'erreur
    assert any(
        "injoignable" in erreur.value.lower()
        for erreur in at.error
    )