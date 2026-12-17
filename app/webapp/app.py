"""
Interface Streamlit — Jour 4, activité 4.4.

L'interface NE charge PAS le modèle : elle APPELLE l'API (séparation front / back).
Lancement (depuis app/, l'API étant démarrée dans un autre terminal) :
    streamlit run webapp/app.py
Variable d'environnement : API_URL (défaut http://127.0.0.1:8000)
"""
from __future__ import annotations

import os
from pathlib import Path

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
    """4.4.c — Appel HTTP et gestion des erreurs."""
    try:
        r = requests.request(
            methode, f"{API_URL}{chemin}",
            json=donnees, timeout=TIMEOUT
        )
    except requests.exceptions.RequestException:
        st.error(
            f"API injoignable : {API_URL}. "
            "Depuis app/, lancez : uvicorn api.main:app --reload"
        )
        return None

    try:
        contenu = r.json()
    except ValueError:
        if r.status_code >= 400:
            st.error(f"Erreur HTTP {r.status_code} : réponse non JSON.")
        else:
            st.error("Réponse JSON invalide.")
        return None

    if r.status_code >= 400:
        detail = contenu.get("detail", "Erreur inconnue") if isinstance(contenu, dict) else contenu
        if r.status_code == 422:
            st.error("Erreur 422 : données refusées par l'API.")
            if isinstance(detail, list):
                for erreur in detail:
                    if isinstance(erreur, dict):
                        champ = ".".join(map(str, erreur.get("loc", [])))
                        st.warning(f"{champ or 'Champ'} : {erreur.get('msg', 'Valeur invalide')}")
                    else:
                        st.warning(str(erreur))
            else:
                st.warning(str(detail))
        else:
            st.error(f"Erreur {r.status_code} : {detail}")
        return None

    if not isinstance(contenu, dict):
        st.error("Format de réponse inattendu : objet JSON requis.")
        return None

    return contenu


def prediction_valide(resultat):
    """Vérifier le contrat de réponse avant l'affichage."""
    try:
        p = float(resultat["positive_probability"])
        return (
            resultat["sentiment"] in ("positive", "negative")
            and 0 <= p <= 1
            and "model_version" in resultat
            and isinstance(resultat.get("warnings", []), list)
        )
    except (KeyError, TypeError, ValueError):
        return False


def pourcentage(valeur):
    return f"{valeur * 100:.1f}".replace(".", ",") + " %"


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
        separators=", ",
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


# 4.4.a — Widgets de saisie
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

    # 4.4.b — Appeler l'API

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
                    if prediction_valide(resultat):
                        st.session_state.resultat = resultat
                        st.session_state.texte_analyse = texte
                    else:
                        st.error("Réponse de prédiction incomplète ou invalide.")

    with st.expander("Données JSON de la requête"):
        st.json(donnees)

# resultat 
with col_resultat:

    st.markdown(
        '<div class="section-title">RÉSULTAT</div>',
        unsafe_allow_html=True
    )

    resultat = st.session_state.resultat

    if resultat is not None:

        sentiment = resultat["sentiment"]

        proba_positive = float(
            resultat["positive_probability"]
        )

        proba_negative = 1 - proba_positive

        version = resultat["model_version"]

        warnings = resultat.get("warnings", [])


        # Déterminer le sentiment et sa probabilité

        if sentiment == "positive":

            label = "POSITIF"

            probabilite_classe = proba_positive

            classe_css = "result-positive"

        else:

            label = "NÉGATIF"

            probabilite_classe = proba_negative

            classe_css = "result-negative"


        # Vérifier que le texte n'a pas changé

        if texte != st.session_state.texte_analyse:

            st.info(
                "Ce résultat correspond à l'avis précédent. "
                "Relancez l'analyse pour le texte actuel."
            )


        # Afficher le sentiment

        st.markdown(
            f'<div class="{classe_css}">{label}</div>',
            unsafe_allow_html=True
        )


        # Métriques demandées par le professeur

        m1, m2 = st.columns(2)

        m1.metric(
            "Sentiment",
            label
        )

        m2.metric(
            "Probabilité de la classe",
            f"{pourcentage(probabilite_classe)}"
        )


        # Jauge de probabilité

        afficher_jauge(
            proba_positive,
            sentiment
        )


        # Probabilités des deux classes

        st.write(
            f"🟢 Positif : {pourcentage(proba_positive)}"
        )

        st.progress(proba_positive)

        st.write(
            f"🔴 Négatif : {pourcentage(proba_negative)}"
        )

        st.progress(proba_negative)


        # Avertissements de l'API

        for avertissement in warnings:

            st.warning(avertissement)


        # Version du modèle

        st.caption(
            f"Version du modèle : {version}"
        )


        # Réponse JSON

        with st.expander("Réponse JSON de l'API"):

            st.json(resultat)


    else:

        st.markdown("""
        <div class="result-placeholder">

            <div style="font-size:48px;color:#22d3ee;">
                ◎
            </div>

            <h3>En attente d'analyse</h3>

            <p>
                Saisissez un avis client puis lancez
                l'analyse pour obtenir une prédiction.
            </p>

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

# 4.4.d — Limites du modèle
st.write("")

st.info(
    "Ce modèle classe la polarité des avis en anglais. "
    "Il ne détecte pas les faux avis."
)

