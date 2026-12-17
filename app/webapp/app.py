"""
Interface Streamlit — Jour 4, activité 4.4.

L'interface NE charge PAS le modèle : elle APPELLE l'API (séparation front / back).
Lancement (depuis app/, l'API étant démarrée dans un autre terminal) :
    streamlit run webapp/app.py
Variable d'environnement : API_URL (défaut http://127.0.0.1:8000)
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 10

st.set_page_config(
    page_title="ReviewAI | Sentiment Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)
CSS = Path(__file__).resolve().parent / "assets" / "style.css"
if CSS.exists():
    st.markdown(
        f"<style>{CSS.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )

def appeler_api(
    methode: str,
    chemin: str,
    donnees: dict | None = None
):
    """Appel HTTP avec messages d'erreur compréhensibles."""

    try:
        r = requests.request(
            methode,
            f"{API_URL}{chemin}",
            json=donnees,
            timeout=TIMEOUT
        )

        r.raise_for_status()

        return r.json()

    except requests.exceptions.RequestException:

        st.error(
            f"API injoignable ou requête échouée : {API_URL}"
        )

        return None

    except ValueError:

        st.error("Réponse JSON invalide.")

        return None


def afficher_jauge(probabilite, sentiment):

    couleur = (
        "#34D399"
        if sentiment == "positive"
        else "#FB7185"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probabilite * 100,

            number={
                "suffix": " %",
                "valueformat": ".1f",
                "font": {
                    "size": 46,
                    "color": couleur
                }
            },

            title={
                "text": "Probabilité positive",
                "font": {
                    "size": 16,
                    "color": "#94A3B8"
                }
            },

            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#64748B"
                },

                "bar": {
                    "color": couleur,
                    "thickness": 0.3
                },

                "bgcolor": "#101827",

                "borderwidth": 1,
                "bordercolor": "#164E63",

                "steps": [
                    {
                        "range": [0, 40],
                        "color": "#3F1626"
                    },
                    {
                        "range": [40, 60],
                        "color": "#3D3420"
                    },
                    {
                        "range": [60, 100],
                        "color": "#064E3B"
                    }
                ],

                "threshold": {
                    "line": {
                        "color": "#E2E8F0",
                        "width": 3
                    },
                    "value": 50
                }
            }
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        height=280,
        margin=dict(l=30, r=30, t=55, b=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

with st.sidebar:

    st.markdown("## ◈ ReviewAI")

    st.caption("État du système")

    etat = appeler_api("GET", "/health")

    if etat is not None:

        st.success("API connectée")

        if etat.get("model_loaded"):

            st.success("Modèle opérationnel")

        else:

            st.warning("Modèle non chargé")

        st.caption(
            f"Version : {etat.get('model_version', 'Inconnue')}"
        )

    else:

        st.warning("Backend indisponible")

    st.divider()

    st.caption("Architecture")

    st.write("Frontend : Streamlit")
    st.write("Backend : FastAPI")
    st.write("Modèle : Régression logistique")

    st.divider()

    st.caption(f"Adresse API : {API_URL}")

# TODO 4.4.d — Afficher en permanence les limites du modèle.

# TODO 4.4.a — Créer les widgets de saisie adaptés aux variables attendues par l'API.
# en_tete
st.markdown("""
<div class="brand">◈ Polarité d'un avis client</div>
<div class="brand-subtitle">
    Neural Sentiment Analysis
</div>
""", unsafe_allow_html=True)

# Conservation des résultats

if "resultat" not in st.session_state:
    st.session_state.resultat = None

if "texte_analyse" not in st.session_state:
    st.session_state.texte_analyse = None
# saisie
col_saisie, col_resultat = st.columns([1.2, 1], gap="large")

with col_saisie:

    st.markdown(
        '<div class="section-title">ANALYSE</div>',
        unsafe_allow_html=True
    )

    texte = st.text_area(
        "Saisissez un avis client en anglais",
        value="This product is amazing! I highly recommend it.",
        height=220,
        max_chars=5000,
        placeholder="Enter your customer review here..."
    )

    donnees = {
        "text": texte
    }

    st.caption(f"{len(texte)} / 5000 caractères")

    analyser = st.button(
        "⚡ Lancer l'analyse IA",
        use_container_width=True
    )

    # TODO 4.4.b — Appeler l'API

if analyser:

    st.session_state.resultat = None
    st.session_state.texte_analyse = None

    if len(texte.strip()) < 3:

        st.warning(
            "Veuillez saisir au moins 3 caractères."
        )

    else:

        with st.spinner("Analyse du sentiment en cours..."):

            resultat = appeler_api(
                "POST",
                "/predict",
                donnees
            )

            if resultat is not None:

                st.session_state.resultat = resultat

                st.session_state.texte_analyse = texte

    with st.expander("Données JSON envoyées à l'API"):
        st.json(donnees)

# resultat
with col_resultat:

    st.markdown(
        '<div class="section-title">RÉSULTAT</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="result-placeholder">
        <div style="font-size:48px;color:#22d3ee;">◎</div>
        <h3>En attente d'analyse</h3>
        <p>Les résultats seront affichés ici
        après la connexion à l'API.</p>
    </div>
    """, unsafe_allow_html=True)
# section statistique
def afficher_statistique(label, valeur):
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{valeur}</div>
    </div>
    """, unsafe_allow_html=True)


col1, col2, col3, col4 = st.columns(4)

with col1:
    afficher_statistique("Accuracy test", "90,3 %")

with col2:
    afficher_statistique("F1-score test", "90,2 %")

with col3:
    afficher_statistique("ROC AUC test", "96,5 %")

with col4:
    afficher_statistique("Dataset", "30 000")


st.caption("Performances expérimentales du Jour 3.")

st.write("")

# limite
st.write("")

st.info(
    "Ce modèle classe la polarité des avis en anglais. "
    "Il ne détecte pas les faux avis."
)

# TODO 4.4.b — Au clic, envoyer la requête à POST /predict et afficher le résultat de façon compréhensible (st.metric).
if st.button("Prédire", type="primary"):
    resultat = appeler_api("POST", "/predict", donnees)
    st.json(resultat)
