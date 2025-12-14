"""
Service de prédiction météorologique
"""

from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from ml_model import WeatherLSTM
from data_collector import WeatherCollector
import config


class WeatherPredictor:
    """Service pour faire des prédictions météo"""
    
    def __init__(self):
        self.model = WeatherLSTM()
        self.collector = WeatherCollector()
        self.model_loaded = False
    
    def load_or_train_model(self, city: str, force_train: bool = False):
        """Charge le modèle ou l'entraîne si nécessaire"""
        model_exists = Path(config.MODEL_PATH).exists()
        
        if model_exists and not force_train:
            print("📂 Chargement du modèle existant...")
            self.model.load_model()
            self.model_loaded = True
            return "loaded"
        else:
            print("🎓 Entraînement d'un nouveau modèle...")
            
            # Générer des données d'entraînement
            print(f"📊 Génération de données pour {city}...")
            df = self.collector.generate_historical_data(city, days=730)
            
            # Entraîner
            metrics = self.model.train(df)
            
            # Sauvegarder
            self.model.save_model()
            self.model_loaded = True
            
            return metrics
    
    def predict_future(self, city: str, days: int = 7) -> pd.DataFrame:
        """Prédit la température pour les N prochains jours"""
        if not self.model_loaded:
            raise ValueError("Le modèle n'est pas chargé. Appelez load_or_train_model() d'abord.")
        
        # Obtenir les données récentes
        print(f"📊 Récupération des données récentes pour {city}...")
        recent_data = self.collector.generate_historical_data(city, days=config.SEQUENCE_LENGTH)
        
        # Faire la prédiction
        print(f"🔮 Prédiction pour les {days} prochains jours...")
        predictions = self.model.predict(recent_data)
        
        # Limiter au nombre de jours demandés
        predictions = predictions[:days]
        
        # Créer un DataFrame avec les résultats
        start_date = datetime.now() + timedelta(days=1)
        dates = [start_date + timedelta(days=i) for i in range(len(predictions))]
        
        results = []
        for i, (date, temp) in enumerate(zip(dates, predictions)):
            # Calculer un niveau de confiance (décroît avec le temps)
            confidence = max(0.6, 0.95 - (i * 0.05))
            
            # Intervalle de confiance (approximatif)
            margin = 2.0 + (i * 0.5)
            
            results.append({
                'date': date,
                'day_name': date.strftime('%A'),
                'temperature': round(float(temp), 1),
                'temp_min': round(float(temp) - margin, 1),
                'temp_max': round(float(temp) + margin, 1),
                'confidence': round(confidence, 2)
            })
        
        df_predictions = pd.DataFrame(results)
        
        print(f"✅ Prédictions générées:")
        print(df_predictions.to_string(index=False))
        
        return df_predictions
    
    def get_current_and_forecast(self, city: str):
        """Récupère la météo actuelle et les prévisions API"""
        try:
            # Météo actuelle
            current = self.collector.get_current_weather(city)
            
            # Prévisions API (5 jours)
            forecast = self.collector.get_forecast(city, days=5)
            
            return {
                'current': current,
                'forecast': forecast,
                'success': True
            }
        except Exception as e:
            return {
                'current': None,
                'forecast': None,
                'success': False,
                'error': str(e)
            }
    
    def compare_predictions(self, city: str):
        """Compare les prédictions ML avec les prévisions API"""
        # Prédictions ML
        ml_predictions = self.predict_future(city, days=5)
        
        # Prévisions API
        api_data = self.get_current_and_forecast(city)
        
        if api_data['success']:
            api_forecast = api_data['forecast']
            
            # Grouper par jour pour l'API
            api_daily = api_forecast.groupby(api_forecast['date'].dt.date).agg({
                'temp': 'mean',
                'temp_min': 'min',
                'temp_max': 'max'
            }).reset_index()
            
            return {
                'ml_predictions': ml_predictions,
                'api_forecast': api_daily,
                'current': api_data['current']
            }
        else:
            return {
                'ml_predictions': ml_predictions,
                'api_forecast': None,
                'current': None
            }
    
    def get_model_info(self):
        """Retourne les informations sur le modèle"""
        if not self.model_loaded:
            return None
        
        model_path = Path(config.MODEL_PATH)
        scaler_path = Path(config.SCALER_PATH)
        history_path = Path(config.HISTORY_PATH)
        
        info = {
            'model_exists': model_path.exists(),
            'scaler_exists': scaler_path.exists(),
            'history_exists': history_path.exists(),
            'sequence_length': config.SEQUENCE_LENGTH,
            'prediction_days': config.PREDICTION_DAYS,
            'features': config.FEATURES,
            'architecture': {
                'lstm_units': config.LSTM_UNITS,
                'dense_units': config.DENSE_UNITS,
                'dropout': config.DROPOUT_RATE
            }
        }
        
        if model_path.exists():
            info['model_size_mb'] = round(model_path.stat().st_size / (1024*1024), 2)
            info['last_modified'] = datetime.fromtimestamp(model_path.stat().st_mtime)
        
        return info


# Test du predictor
if __name__ == "__main__":
    print("="*60)
    print("🧪 TEST DU PREDICTOR")
    print("="*60)
    
    predictor = WeatherPredictor()
    
    # Charger ou entraîner le modèle
    print("\n1️⃣  Chargement/Entraînement du modèle...")
    result = predictor.load_or_train_model("Casablanca", force_train=True)
    
    # Faire des prédictions
    print("\n2️⃣  Prédictions ML pour 7 jours...")
    predictions = predictor.predict_future("Casablanca", days=7)
    
    # Informations sur le modèle
    print("\n3️⃣  Informations sur le modèle...")
    info = predictor.get_model_info()
    if info:
        print(f"   Taille du modèle: {info.get('model_size_mb', 0)} MB")
        print(f"   Dernière modification: {info.get('last_modified', 'N/A')}")
    
    print("\n" + "="*60)
    print("✅ Test terminé!")
    print("="*60)