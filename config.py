"""
Configuration pour l'application Weather Prediction avec Streamlit
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Charger les variables d'environnement
load_dotenv()

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

# Créer les dossiers si nécessaire
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# API Keys
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
VISUAL_CROSSING_KEY = os.getenv("VISUAL_CROSSING_KEY", "")

# URLs API
OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"
VISUAL_CROSSING_BASE_URL = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"

# Configuration du modèle ML
SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", 60))
PREDICTION_DAYS = int(os.getenv("PREDICTION_DAYS", 7))
EPOCHS = int(os.getenv("EPOCHS", 50))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
VALIDATION_SPLIT = 0.2

# Features utilisées
FEATURES = ["temp", "humidity", "pressure", "wind_speed"]

# Architecture du modèle
LSTM_UNITS = [128, 64, 32]
DROPOUT_RATE = 0.2
DENSE_UNITS = [64, 32]
LEARNING_RATE = 0.001

# Chemins des fichiers du modèle
MODEL_PATH = str(MODELS_DIR / "weather_lstm.h5")
SCALER_PATH = str(MODELS_DIR / "scaler.pkl")
HISTORY_PATH = str(MODELS_DIR / "training_history.json")

# Villes par défaut
DEFAULT_CITIES = [
    "Casablanca",
    "Rabat",
    "Marrakech",
    "Fes",
    "Tangier",
    "Agadir",
    "Meknes"
]

# Paramètres d'affichage
PAGE_TITLE = "🌤️ Weather Prediction ML"
PAGE_ICON = "🌤️"
LAYOUT = "wide"

# Couleurs pour les graphiques
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'success': '#2ca02c',
    'danger': '#d62728',
    'warning': '#ff9800',
    'info': '#17a2b8'
}

def validate_config():
    """Vérifie la configuration"""
    if not OPENWEATHER_API_KEY:
        print("⚠️  Warning: OpenWeather API key not configured")
        return False
    return True

if __name__ == "__main__":
    print("="*60)
    print("🔧 Configuration Weather Prediction")
    print("="*60)
    print(f"📁 Base Directory: {BASE_DIR}")
    print(f"🔑 OpenWeather API: {'✅ Configured' if OPENWEATHER_API_KEY else '❌ Missing'}")
    print(f"🔑 Visual Crossing API: {'✅ Configured' if VISUAL_CROSSING_KEY else '❌ Missing'}")
    print(f"📊 Sequence Length: {SEQUENCE_LENGTH} days")
    print(f"📅 Prediction Days: {PREDICTION_DAYS} days")
    print(f"🎯 Epochs: {EPOCHS}")
    print(f"📦 Batch Size: {BATCH_SIZE}")
    print("="*60)