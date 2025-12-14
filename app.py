"""
Application Streamlit - Prédiction Météo avec Machine Learning
Projet de Fin d'Année - Villes du Maroc
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from pathlib import Path
import time

# Imports locaux
import config
from data_collector import WeatherCollector
from ml_model import WeatherLSTM
from predictor import WeatherPredictor

# Configuration de la page
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout=config.LAYOUT,
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


# ============================================
# FONCTIONS UTILITAIRES
# ============================================

@st.cache_resource
def load_predictor():
    """Charge le predictor (mis en cache)"""
    return WeatherPredictor()

@st.cache_data(ttl=3600)
def get_current_weather_cached(city: str):
    """Récupère la météo actuelle (cache 1h)"""
    collector = WeatherCollector()
    try:
        return collector.get_current_weather(city)
    except Exception as e:
        return None

def display_weather_icon(icon_code: str):
    """Affiche l'icône météo OpenWeather"""
    icon_url = f"http://openweathermap.org/img/wn/{icon_code}@2x.png"
    return icon_url


# ============================================
# SIDEBAR - NAVIGATION
# ============================================

def render_sidebar():
    """Affiche la sidebar avec navigation et configuration"""
    
    st.sidebar.markdown("# 🌤️ Navigation")
    
    page = st.sidebar.radio(
        "Choisir une page",
        ["🏠 Accueil", "📊 Prédictions ML", "🌍 Météo Actuelle", "⚙️ Entraînement", "📈 Statistiques"]
    )
    
    st.sidebar.markdown("---")
    
    # Sélection de la ville
    st.sidebar.markdown("### 🏙️ Sélection de la Ville")
    
    city_option = st.sidebar.selectbox(
        "Choisir une ville",
        ["Sélection rapide"] + config.DEFAULT_CITIES + ["Autre ville..."]
    )
    
    if city_option == "Autre ville...":
        city = st.sidebar.text_input("Entrez le nom de la ville", "Casablanca")
    elif city_option == "Sélection rapide":
        city = "Casablanca"
    else:
        city = city_option
    
    st.sidebar.markdown("---")
    
    # Informations sur le modèle
    st.sidebar.markdown("### ℹ️ Info Modèle")
    model_path = Path(config.MODEL_PATH)
    if model_path.exists():
        st.sidebar.success("✅ Modèle entraîné disponible")
        size_mb = model_path.stat().st_size / (1024*1024)
        st.sidebar.info(f"📦 Taille: {size_mb:.2f} MB")
    else:
        st.sidebar.warning("⚠️ Modèle non entraîné")
        st.sidebar.info("Allez dans 'Entraînement' pour créer le modèle")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 👨‍💻 Projet de Fin d'Année")
    st.sidebar.markdown("**Science des Données & IA**")
    st.sidebar.markdown("*Prédiction Météorologique avec LSTM*")
    
    return page, city


# ============================================
# PAGE 1 : ACCUEIL
# ============================================

def page_home():
    """Page d'accueil"""
    
    st.markdown("<h1 class='main-header'>🌤️ Weather Prediction ML</h1>", unsafe_allow_html=True)
    st.markdown("### Plateforme de Prédiction Météorologique Intelligente")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Objectif</h3>
            <p>Prédire la température des 7 prochains jours en utilisant un modèle LSTM entraîné sur des données historiques.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🤖 Technologie</h3>
            <p>Deep Learning (LSTM), TensorFlow, Streamlit, API OpenWeatherMap</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>🇲🇦 Villes</h3>
            <p>Optimisé pour les principales villes du Maroc : Casablanca, Rabat, Marrakech, Fes, etc.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Fonctionnalités
    st.markdown("## 🎨 Fonctionnalités")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📊 Prédictions ML
        - Prévisions sur 7 jours
        - Intervalles de confiance
        - Graphiques interactifs
        - Comparaison avec API
        
        ### 🌍 Météo Actuelle
        - Données en temps réel
        - Informations détaillées
        - Conditions actuelles
        """)
    
    with col2:
        st.markdown("""
        ### ⚙️ Entraînement
        - Entraînement personnalisé
        - Suivi en temps réel
        - Métriques de performance
        - Sauvegarde automatique
        
        ### 📈 Statistiques
        - Historique des données
        - Analyse des tendances
        - Visualisations avancées
        """)
    
    st.markdown("---")
    
    # Guide rapide
    st.markdown("## 🚀 Guide Rapide")
    
    st.info("""
    **Pour commencer :**
    1. 📊 Allez dans **Prédictions ML** pour voir les prévisions
    2. ⚙️ Si le modèle n'est pas entraîné, allez dans **Entraînement**
    3. 🌍 Consultez la **Météo Actuelle** pour les conditions en temps réel
    4. 📈 Explorez les **Statistiques** pour l'analyse des données
    """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>🎓 Projet de Fin d'Année - Science des Données & Intelligence Artificielle</p>
        <p>Développé avec ❤️ en utilisant Streamlit, TensorFlow et OpenWeatherMap API</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================
# PAGE 2 : PRÉDICTIONS ML
# ============================================

def page_predictions(city: str):
    """Page des prédictions ML"""
    
    st.markdown(f"# 🔮 Prédictions ML pour {city}")
    st.markdown("### Prévisions générées par Intelligence Artificielle")
    
    # Vérifier si le modèle existe
    if not Path(config.MODEL_PATH).exists():
        st.error("❌ Le modèle n'est pas encore entraîné!")
        st.info("👉 Allez dans la page **Entraînement** pour créer le modèle.")
        
        if st.button("🎓 Aller à l'Entraînement"):
            st.session_state['page'] = "⚙️ Entraînement"
            st.rerun()
        return
    
    # Charger le predictor
    predictor = load_predictor()
    
    # Bouton pour recharger le modèle
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔄 Recharger Modèle"):
            st.cache_resource.clear()
            st.success("Modèle rechargé!")
    
    # Charger le modèle
    with st.spinner(f"🔄 Chargement du modèle pour {city}..."):
        try:
            predictor.load_or_train_model(city, force_train=False)
        except Exception as e:
            st.error(f"Erreur : {str(e)}")
            return
    
    # Paramètres de prédiction
    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        days = st.slider("Nombre de jours à prédire", 1, 14, 7)
    
    with col2:
        if st.button("🔮 Générer Prédictions", type="primary"):
            st.session_state['generate_predictions'] = True
    
    # Générer les prédictions
    if st.session_state.get('generate_predictions', False):
        with st.spinner("🤖 Génération des prédictions..."):
            try:
                predictions_df = predictor.predict_future(city, days=days)
                
                # Afficher les prédictions
                st.success(f"✅ Prédictions générées pour les {days} prochains jours")
                
                # Métriques en haut
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "🌡️ Température Moyenne",
                        f"{predictions_df['temperature'].mean():.1f}°C"
                    )
                
                with col2:
                    st.metric(
                        "📈 Maximum",
                        f"{predictions_df['temp_max'].max():.1f}°C"
                    )
                
                with col3:
                    st.metric(
                        "📉 Minimum",
                        f"{predictions_df['temp_min'].min():.1f}°C"
                    )
                
                with col4:
                    st.metric(
                        "🎯 Confiance Moyenne",
                        f"{predictions_df['confidence'].mean():.0%}"
                    )
                
                st.markdown("---")
                
                # Graphique interactif
                st.markdown("### 📊 Graphique des Prédictions")
                
                fig = go.Figure()
                
                # Ligne de température
                fig.add_trace(go.Scatter(
                    x=predictions_df['date'],
                    y=predictions_df['temperature'],
                    name='Température',
                    line=dict(color='#1f77b4', width=3),
                    mode='lines+markers'
                ))
                
                # Intervalle de confiance
                fig.add_trace(go.Scatter(
                    x=predictions_df['date'],
                    y=predictions_df['temp_max'],
                    name='Max',
                    line=dict(color='rgba(255,0,0,0.3)', dash='dash'),
                    mode='lines'
                ))
                
                fig.add_trace(go.Scatter(
                    x=predictions_df['date'],
                    y=predictions_df['temp_min'],
                    name='Min',
                    line=dict(color='rgba(0,0,255,0.3)', dash='dash'),
                    mode='lines',
                    fill='tonexty',
                    fillcolor='rgba(173,216,230,0.2)'
                ))
                
                fig.update_layout(
                    title=f"Prédictions de Température - {city}",
                    xaxis_title="Date",
                    yaxis_title="Température (°C)",
                    hovermode='x unified',
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Tableau détaillé
                st.markdown("### 📋 Détails des Prédictions")
                
                # Formater le dataframe pour l'affichage
                display_df = predictions_df.copy()
                display_df['date'] = display_df['date'].dt.strftime('%d/%m/%Y')
                display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.0%}")
                display_df.columns = ['Date', 'Jour', 'Temp (°C)', 'Min (°C)', 'Max (°C)', 'Confiance']
                
                st.dataframe(display_df, use_container_width=True, hide_index=True)
                
                # Bouton de téléchargement
                csv = predictions_df.to_csv(index=False)
                st.download_button(
                    label="📥 Télécharger les Prédictions (CSV)",
                    data=csv,
                    file_name=f"predictions_{city}_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"❌ Erreur lors de la génération : {str(e)}")


# ============================================
# PAGE 3 : MÉTÉO ACTUELLE
# ============================================

def page_current_weather(city: str):
    """Page météo actuelle"""
    
    st.markdown(f"# 🌍 Météo Actuelle - {city}")
    
    # Récupérer la météo
    with st.spinner("🔄 Récupération des données..."):
        current = get_current_weather_cached(city)
    
    if current is None:
        st.error("❌ Impossible de récupérer la météo pour cette ville")
        st.info("Vérifiez que le nom de la ville est correct et que vous avez une connexion internet.")
        return
    
    # Affichage de la météo actuelle
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"## {current['city']}, {current['country']}")
        st.markdown(f"### {current['description'].title()}")
        st.markdown(f"*Dernière mise à jour : {datetime.now().strftime('%H:%M:%S')}*")
    
    with col2:
        if 'icon' in current:
            st.image(display_weather_icon(current['icon']), width=100)
    
    st.markdown("---")
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🌡️ Température", f"{current['temp']:.1f}°C")
    
    with col2:
        st.metric("💧 Humidité", f"{current['humidity']}%")
    
    with col3:
        st.metric("🌬️ Vent", f"{current['wind_speed']} m/s")
    
    with col4:
        st.metric("🔽 Pression", f"{current['pressure']} hPa")
    
    # Températures min/max
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"📉 **Température Minimale** : {current['temp_min']:.1f}°C")
    
    with col2:
        st.info(f"📈 **Température Maximale** : {current['temp_max']:.1f}°C")
    
    # Prévisions API (5 jours)
    st.markdown("---")
    st.markdown("## 📅 Prévisions API (5 jours)")
    
    collector = WeatherCollector()
    
    with st.spinner("🔄 Récupération des prévisions..."):
        try:
            forecast = collector.get_forecast(city, days=5)
            
            # Grouper par jour
            forecast['date_only'] = forecast['date'].dt.date
            daily_forecast = forecast.groupby('date_only').agg({
                'temp': 'mean',
                'temp_min': 'min',
                'temp_max': 'max',
                'humidity': 'mean'
            }).reset_index()
            
            # Graphique
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=daily_forecast['date_only'],
                y=daily_forecast['temp'],
                name='Température Moyenne',
                line=dict(color='#ff7f0e', width=3),
                mode='lines+markers'
            ))
            
            fig.update_layout(
                title="Prévisions API - 5 Prochains Jours",
                xaxis_title="Date",
                yaxis_title="Température (°C)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Tableau
            display_forecast = daily_forecast.copy()
            display_forecast.columns = ['Date', 'Temp Moy (°C)', 'Min (°C)', 'Max (°C)', 'Humidité (%)']
            st.dataframe(display_forecast, use_container_width=True, hide_index=True)
            
        except Exception as e:
            st.error(f"Erreur : {str(e)}")


# ============================================
# PAGE 4 : ENTRAÎNEMENT
# ============================================

def page_training(city: str):
    """Page d'entraînement du modèle"""
    
    st.markdown("# ⚙️ Entraînement du Modèle")
    st.markdown(f"### Configuration pour {city}")
    
    # Vérifier si modèle existe
    model_exists = Path(config.MODEL_PATH).exists()
    
    if model_exists:
        st.success("✅ Un modèle entraîné existe déjà")
        col1, col2 = st.columns(2)
        with col1:
            force_retrain = st.checkbox("🔄 Forcer le réentraînement")
        with col2:
            model_path = Path(config.MODEL_PATH)
            size_mb = model_path.stat().st_size / (1024*1024)
            st.info(f"📦 Taille actuelle : {size_mb:.2f} MB")
    else:
        st.warning("⚠️ Aucun modèle entraîné trouvé")
        force_retrain = True
    
    st.markdown("---")
    
    # SOURCE DES DONNÉES
    st.markdown("### 📊 Source des Données")
    
    data_source = st.radio(
        "Choisir la source des données",
        ["📂 Dataset CSV (Recommandé)", "🎭 Données Synthétiques"],
        help="Le dataset CSV donne de meilleures prédictions"
    )
    
    # Vérifier si un dataset existe
    from pathlib import Path
    csv_files = list(config.RAW_DATA_DIR.glob("*.csv"))
    
    if data_source == "📂 Dataset CSV (Recommandé)":
        if csv_files:
            st.success(f"✅ {len(csv_files)} dataset(s) trouvé(s) dans data/raw/")
            
            # Afficher les datasets disponibles
            with st.expander("📋 Voir les datasets disponibles"):
                for csv_file in csv_files:
                    size_mb = csv_file.stat().st_size / (1024*1024)
                    st.info(f"📄 {csv_file.name} ({size_mb:.2f} MB)")
        else:
            st.warning("⚠️ Aucun dataset trouvé dans data/raw/")
            st.info("""
            **Pour ajouter un dataset :**
            1. Téléchargez un dataset météo (format CSV)
            2. Placez-le dans : `data/raw/`
            3. Le système le détectera automatiquement
            
            **Datasets recommandés :**
            - [Morocco Weather Dataset](https://www.kaggle.com/datasets/mnassrib/morocco-weather-dataset)
            - [Historical Weather Data](https://www.kaggle.com/datasets/selfishgene/historical-hourly-weather-data)
            """)
            
            # Option de fallback
            st.markdown("---")
            if st.checkbox("🎭 Utiliser les données synthétiques en attendant"):
                data_source = "🎭 Données Synthétiques"
    
    st.markdown("---")
    
    # Paramètres d'entraînement
    st.markdown("### 🎯 Paramètres d'Entraînement")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        epochs = st.number_input("Nombre d'Epochs", 5, 100, config.EPOCHS, step=5)
    
    with col2:
        batch_size = st.number_input("Batch Size", 8, 64, config.BATCH_SIZE, step=8)
    
    with col3:
        if data_source == "🎭 Données Synthétiques":
            days = st.number_input("Jours d'historique", 180, 1000, 730, step=30)
        else:
            st.info("Toutes les données du CSV seront utilisées")
    
    # Informations
    st.info(f"""
    **Configuration actuelle :**
    - 🏙️ Ville : {city}
    - 📊 Séquence : {config.SEQUENCE_LENGTH} jours
    - 🎯 Prédiction : {config.PREDICTION_DAYS} jours
    - 🧠 Architecture : LSTM {config.LSTM_UNITS}
    - ⏱️ Temps estimé : ~{epochs * 2} secondes
    """)
    
    st.markdown("---")
    
    # Bouton d'entraînement
    if st.button("🚀 Lancer l'Entraînement", type="primary"):
        
        # Collecter les données
        st.markdown("### 📊 Étape 1/3 : Collecte des Données")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("Génération des données historiques...")
        collector = WeatherCollector()
        df = collector.generate_historical_data(city, days=days)
        progress_bar.progress(33)
        st.success(f"✅ {len(df)} jours de données générés")
        
        # Entraîner le modèle
        st.markdown("### 🎓 Étape 2/3 : Entraînement du Modèle")
        status_text.text("Entraînement en cours...")
        
        model = WeatherLSTM()
        
        # Placeholder pour les logs
        log_placeholder = st.empty()
        
        try:
            # Entraînement
            metrics = model.train(df, epochs=epochs, batch_size=batch_size)
            progress_bar.progress(66)
            
            # Afficher les métriques
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("📉 Loss Finale", f"{metrics['train_loss']:.4f}")
            with col2:
                st.metric("📊 MAE", f"{metrics['train_mae']:.2f}°C")
            with col3:
                st.metric("✅ Val Loss", f"{metrics['val_loss']:.4f}")
            with col4:
                st.metric("🎯 Val MAE", f"{metrics['val_mae']:.2f}°C")
            
            # Sauvegarder
            st.markdown("### 💾 Étape 3/3 : Sauvegarde")
            status_text.text("Sauvegarde du modèle...")
            model.save_model()
            progress_bar.progress(100)
            
            st.success("🎉 Entraînement terminé avec succès!")
            
            # Graphique de l'historique
            if model.history:
                st.markdown("### 📈 Évolution de l'Entraînement")
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    y=model.history.history['loss'],
                    name='Loss (Train)',
                    line=dict(color='blue')
                ))
                
                fig.add_trace(go.Scatter(
                    y=model.history.history['val_loss'],
                    name='Loss (Validation)',
                    line=dict(color='red', dash='dash')
                ))
                
                fig.update_layout(
                    title="Évolution de la Loss",
                    xaxis_title="Epoch",
                    yaxis_title="Loss",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            st.balloons()
            
        except Exception as e:
            st.error(f"❌ Erreur pendant l'entraînement : {str(e)}")
            progress_bar.progress(0)


# ============================================
# PAGE 5 : STATISTIQUES
# ============================================

def page_statistics(city: str):
    """Page de statistiques"""
    
    st.markdown("# 📈 Statistiques et Analyse")
    st.markdown(f"### Données historiques pour {city}")
    
    # Générer des données
    collector = WeatherCollector()
    
    with st.spinner("📊 Chargement des données..."):
        df = collector.generate_historical_data(city, days=365)
    
    st.success(f"✅ {len(df)} jours de données chargés")
    
    # Statistiques descriptives
    st.markdown("---")
    st.markdown("### 📊 Statistiques Descriptives")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🌡️ Temp Moyenne", f"{df['temp'].mean():.1f}°C")
    
    with col2:
        st.metric("📈 Temp Max", f"{df['temp'].max():.1f}°C")
    
    with col3:
        st.metric("📉 Temp Min", f"{df['temp'].min():.1f}°C")
    
    with col4:
        st.metric("📊 Écart-type", f"{df['temp'].std():.1f}°C")
    
    # Graphiques
    st.markdown("---")
    st.markdown("### 📈 Visualisations")
    
    tab1, tab2, tab3 = st.tabs(["📊 Évolution Temporelle", "📉 Distribution", "🔥 Heatmap"])
    
    with tab1:
        fig = px.line(df, x='date', y='temp', title=f"Évolution de la Température - {city}")
        fig.update_traces(line_color='#1f77b4')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = px.histogram(df, x='temp', nbins=30, title="Distribution des Températures")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Créer une heatmap par mois
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        
        heatmap_data = df.pivot_table(values='temp', index='day', columns='month', aggfunc='mean')
        
        fig = px.imshow(
            heatmap_data,
            labels=dict(x="Mois", y="Jour", color="Température"),
            title="Heatmap Température (Jour x Mois)",
            aspect="auto"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Tableau de données
    st.markdown("---")
    st.markdown("### 📋 Aperçu des Données")
    st.dataframe(df.head(20), use_container_width=True)


# ============================================
# MAIN - POINT D'ENTRÉE
# ============================================

def main():
    """Fonction principale"""
    
    # Initialiser session state
    if 'generate_predictions' not in st.session_state:
        st.session_state['generate_predictions'] = False
    
    # Render sidebar et obtenir la page sélectionnée
    page, city = render_sidebar()
    
    # Router vers la bonne page
    if page == "🏠 Accueil":
        page_home()
    
    elif page == "📊 Prédictions ML":
        page_predictions(city)
    
    elif page == "🌍 Météo Actuelle":
        page_current_weather(city)
    
    elif page == "⚙️ Entraînement":
        page_training(city)
    
    elif page == "📈 Statistiques":
        page_statistics(city)


if __name__ == "__main__":
    main()