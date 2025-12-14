"""
🌤️ Weather AI
Application Streamlit de prédiction météo avec Machine Learning
Version améliorée – stable & professionnelle
"""

# =====================================================
# IMPORTS
# =====================================================
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path

import config
from data_collector import WeatherCollector
from ml_model import WeatherLSTM
from predictor import WeatherPredictor


# =====================================================
# CONFIGURATION STREAMLIT
# =====================================================
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# CSS GLOBAL
# =====================================================
st.markdown("""
<style>

/* =========================
   FOND GLOBAL – CLAIR
========================= */
.stApp {
    background: linear-gradient(135deg, #eef2ff 0%, #f8fafc 100%);
    font-family: "Segoe UI", sans-serif;
    color: #1f2937;
}

/* =========================
   CONTAINER PRINCIPAL
========================= */
.container {
    background: #ffffff;
    border-radius: 24px;
    padding: 2.2rem;
    margin-bottom: 2rem;
    box-shadow: 0 10px 25px rgba(0,0,0,0.08);
}

/* =========================
   TITRES
========================= */
.title {
    font-size: 2.4rem;
    font-weight: 700;
    color: #1e3a8a; /* bleu foncé */
    margin-bottom: 1.2rem;
}

/* =========================
   CARTES / METRICS
========================= */
.card {
    background: #ffffff;
    border-radius: 20px;
    padding: 1.6rem;
    border: 1px solid #e5e7eb;
    text-align: center;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}

.card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 20px rgba(0,0,0,0.1);
}

.card b {
    color: #374151;
}

/* Valeurs importantes */
.metric {
    font-size: 2.2rem;
    font-weight: 700;
    color: #2563eb; /* bleu clair lisible */
}

/* =========================
   BOUTONS
========================= */
.stButton>button {
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white;
    border-radius: 16px;
    padding: 0.7rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    border: none;
    box-shadow: 0 6px 15px rgba(59,130,246,0.35);
    transition: all 0.3s ease;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 22px rgba(59,130,246,0.45);
}

/* =========================
   SELECTBOX / SLIDER
========================= */
.stSelectbox>div>div,
.stSlider>div {
    border-radius: 14px;
}

/* =========================
   TABLES & DATAFRAME
========================= */
.dataframe {
    border-radius: 16px;
}

/* =========================
   GRAPHIQUES
========================= */
.js-plotly-plot {
    border-radius: 20px;
}

/* =========================
   TEXTE STREAMLIT
========================= */
p, li, span, label {
    color: #374151;
    font-size: 1rem;
}

/* =========================
   CACHER STREAMLIT
========================= */
#MainMenu, footer, header {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)




# =====================================================
# CACHES
# =====================================================
@st.cache_resource
def load_predictor():
    return WeatherPredictor()

@st.cache_data(ttl=1800)
def load_current_weather(city):
    return WeatherCollector().get_current_weather(city)


# =====================================================
# OUTILS
# =====================================================
def weather_emoji(desc):
    desc = desc.lower()
    if "sun" in desc or "clear" in desc:
        return "☀️"
    if "cloud" in desc:
        return "☁️"
    if "rain" in desc:
        return "🌧️"
    if "storm" in desc:
        return "⛈️"
    return "🌤️"


# =====================================================
# NAVIGATION
# =====================================================
if "page" not in st.session_state:
    st.session_state.page = "Accueil"

cols = st.columns([1,1,1,1,1,2])
pages = ["Accueil", "Météo", "Prédictions", "Entraînement", "Stats"]

for col, p in zip(cols[:5], pages):
    with col:
        if st.button(p):
            st.session_state.page = p
            st.rerun()

with cols[5]:
    city = st.selectbox("Ville", config.DEFAULT_CITIES)


# =====================================================
# PAGE : ACCUEIL
# =====================================================
# =====================================================
# PAGE : ACCUEIL (PERTINENTE & PROFESSIONNELLE)
# =====================================================
if st.session_state.page == "Accueil":

    st.markdown("<div class='container'>", unsafe_allow_html=True)

    # Titre principal
    st.markdown("""
        <div class="title">
            🌤️ Weather AI – Prédiction Météorologique Intelligente
        </div>
        <p style="font-size:1.15rem; max-width:900px;">
            Cette application utilise le <strong>Machine Learning</strong> pour analyser 
            les données météorologiques historiques et fournir des 
            <strong>prévisions fiables et exploitables</strong>.
        </p>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Objectifs du projet
    st.markdown("""
        <h3>🎯 Objectifs du projet</h3>
        <ul style="line-height:1.9;">
            <li>Analyser l’évolution climatique à partir de données historiques</li>
            <li>Entraîner un modèle intelligent de prédiction météo</li>
            <li>Visualiser les prévisions de manière claire et interactive</li>
            <li>Offrir un outil d’aide à la décision</li>
        </ul>
    """, unsafe_allow_html=True)

    # Architecture & techno
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <h3>🧠 Intelligence Artificielle</h3>
            <ul style="line-height:1.8;">
                <li>Modèle de prédiction basé sur le Machine Learning</li>
                <li>Apprentissage sur données météo réelles</li>
                <li>Prédictions sur plusieurs jours</li>
                <li>Évaluation par métriques (MAE, Loss)</li>
            </ul>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <h3>🛠️ Technologies utilisées</h3>
            <ul style="line-height:1.8;">
                <li><strong>Python</strong> – traitement & modélisation</li>
                <li><strong>Streamlit</strong> – interface web interactive</li>
                <li><strong>Plotly</strong> – visualisation des données</li>
                <li><strong>Pandas / NumPy</strong> – analyse des données</li>
            </ul>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Guide utilisateur
    st.markdown("""
        <h3>🚀 Comment utiliser l’application ?</h3>
        <ol style="line-height:1.9;">
            <li>Sélectionner une <strong>ville</strong></li>
            <li>Consulter la <strong>météo actuelle</strong></li>
            <li>Lancer les <strong>prédictions IA</strong></li>
            <li>Analyser les <strong>statistiques historiques</strong></li>
        </ol>
    """, unsafe_allow_html=True)

    # Message final
    st.markdown("""
        <div style="
            background:#eff6ff;
            border-left:5px solid #2563eb;
            padding:1rem;
            border-radius:12px;
            margin-top:1.5rem;
            font-size:1rem;">
            📌 <strong>Projet académique :</strong> Cette application a été développée 
            dans le cadre d’un projet d’ingénierie visant à appliquer 
            les concepts du Machine Learning à un cas réel.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# PAGE : MÉTÉO
# =====================================================
elif st.session_state.page == "Météo":
    data = load_current_weather(city)

    st.markdown("<div class='container'>", unsafe_allow_html=True)
    st.markdown(f"<div class='title'>{weather_emoji(data['description'])} {city}</div>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Température", f"{data['temp']:.1f} °C"),
        ("Humidité", f"{data['humidity']} %"),
        ("Vent", f"{data['wind_speed']} m/s"),
        ("Pression", f"{data['pressure']} hPa")
    ]

    for col, (label, value) in zip([col1,col2,col3,col4], metrics):
        with col:
            st.markdown(f"<div class='card'><b>{label}</b><div class='metric'>{value}</div></div>", unsafe_allow_html=True)

    st.caption(f"Mise à jour : {datetime.now().strftime('%H:%M')}")
    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# PAGE : PRÉDICTIONS
# =====================================================
elif st.session_state.page == "Prédictions":
    st.markdown("<div class='container'>", unsafe_allow_html=True)
    st.markdown(f"<div class='title'>🔮 Prédictions IA – {city}</div>", unsafe_allow_html=True)

    if not Path(config.MODEL_PATH).exists():
        st.warning("⚠️ Modèle non entraîné. Allez dans *Entraînement*.")
    else:
        days = st.slider("Nombre de jours", 3, 14, 7)

        if st.button("Lancer la prédiction"):
            predictor = load_predictor()
            df = predictor.predict_future(city, days)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["date"],
                y=df["temperature"],
                mode="lines+markers",
                line=dict(width=4)
            ))

            fig.update_layout(
                title="Prévision de température (°C)",
                height=400
            )

            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# PAGE : ENTRAÎNEMENT
# =====================================================
elif st.session_state.page == "Entraînement":
    st.markdown("<div class='container'>", unsafe_allow_html=True)
    st.markdown("<div class='title'>⚙️ Entraînement du modèle</div>", unsafe_allow_html=True)

    epochs = st.slider("Epochs", 10, 100, 50)
    days = st.slider("Jours historiques", 180, 730, 365)

    if st.button("Démarrer l'entraînement"):
        with st.spinner("Entraînement en cours..."):
            collector = WeatherCollector()
            df = collector.generate_historical_data(city, days)
            model = WeatherLSTM()
            metrics = model.train(df, epochs=epochs)
            model.save_model()

        st.success("✅ Modèle entraîné avec succès")
        st.metric("Loss", round(metrics["train_loss"], 4))

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# PAGE : STATS
# =====================================================
elif st.session_state.page == "Stats":
    st.markdown("<div class='container'>", unsafe_allow_html=True)
    st.markdown("<div class='title'>📊 Statistiques météo</div>", unsafe_allow_html=True)

    df = WeatherCollector().generate_historical_data(city, 365)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"],
        y=df["temp"],
        fill="tozeroy"
    ))
    fig.update_layout(title="Température sur 1 an")

    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<br><br>
<hr style="border: none; height: 1px; background: #e5e7eb;">

<div style="
    text-align: center;
    padding: 0.8rem;
    color: #4b5563;
    font-size: 0.9rem;
">
    © 2025 — Developed by <strong>Eng.Yasmine Laanaya</strong>
</div>
""", unsafe_allow_html=True)
