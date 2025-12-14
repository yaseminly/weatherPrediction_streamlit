"""
Collecteur de données météorologiques
Supporte : API en temps réel + Datasets CSV
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
from pathlib import Path
import config

class WeatherCollector:
    """Collecte les données météo depuis API et Datasets"""
    
    def __init__(self):
        self.api_key = config.OPENWEATHER_API_KEY
        self.base_url = config.OPENWEATHER_BASE_URL
    
    # ============================================
    # CHARGEMENT DE DATASET CSV
    # ============================================
    
    def load_dataset_from_csv(self, filepath: str) -> pd.DataFrame:
        """
        Charge un dataset météo depuis un fichier CSV
        
        Args:
            filepath: Chemin vers le fichier CSV
        
        Returns:
            DataFrame avec les données météo
        """
        print(f"📂 Chargement du dataset depuis {filepath}...")
        
        try:
            # Charger le CSV
            df = pd.read_csv(filepath)
            
            print(f"✅ Dataset chargé : {len(df)} lignes")
            print(f"📊 Colonnes disponibles : {list(df.columns)}")
            
            # Détecter et convertir la colonne de date
            date_columns = ['date', 'Date', 'datetime', 'DateTime', 'time', 'Time', 'timestamp']
            date_col = None
            
            for col in date_columns:
                if col in df.columns:
                    date_col = col
                    break
            
            if date_col:
                df['date'] = pd.to_datetime(df[date_col], errors='coerce')
                print(f"✅ Colonne date détectée : {date_col}")
            else:
                print("⚠️  Aucune colonne date trouvée, génération automatique...")
                # Générer des dates si aucune colonne date
                end_date = datetime.now()
                dates = [end_date - timedelta(days=i) for i in range(len(df))]
                dates.reverse()
                df['date'] = dates
            
            # Standardiser les noms de colonnes
            df = self._standardize_columns(df)
            
            # Nettoyer les données
            df = self._clean_data(df)
            
            print(f"✅ Dataset préparé : {len(df)} lignes valides")
            return df
            
        except Exception as e:
            print(f"❌ Erreur lors du chargement : {e}")
            raise
    
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardise les noms de colonnes"""
        
        # Mapping des colonnes possibles
        column_mapping = {
            # Température
            'temperature': 'temp',
            'Temperature': 'temp',
            'temp_c': 'temp',
            'Temp': 'temp',
            'avg_temp': 'temp',
            'mean_temp': 'temp',
            
            # Humidité
            'Humidity': 'humidity',
            'humidity_percent': 'humidity',
            'hum': 'humidity',
            
            # Pression
            'Pressure': 'pressure',
            'pressure_mb': 'pressure',
            'sea_level_pressure': 'pressure',
            
            # Vent
            'wind_speed': 'wind_speed',
            'Wind Speed': 'wind_speed',
            'wind': 'wind_speed',
            'windspeed': 'wind_speed'
        }
        
        # Renommer les colonnes
        df = df.rename(columns=column_mapping)
        
        # Vérifier les colonnes obligatoires
        required_cols = ['temp', 'humidity', 'pressure', 'wind_speed']
        
        for col in required_cols:
            if col not in df.columns:
                print(f"⚠️  Colonne manquante '{col}', génération avec valeurs moyennes")
                
                if col == 'temp':
                    df[col] = 20.0  # Température moyenne
                elif col == 'humidity':
                    df[col] = 65.0
                elif col == 'pressure':
                    df[col] = 1013.0
                elif col == 'wind_speed':
                    df[col] = 5.0
        
        return df
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Nettoie les données"""
        
        # Supprimer les lignes avec date invalide
        df = df.dropna(subset=['date'])
        
        # Supprimer les doublons de date
        df = df.drop_duplicates(subset=['date'], keep='first')
        
        # Trier par date
        df = df.sort_values('date').reset_index(drop=True)
        
        # Remplir les valeurs manquantes
        numeric_cols = ['temp', 'humidity', 'pressure', 'wind_speed']
        for col in numeric_cols:
            if col in df.columns:
                # Interpolation linéaire pour les valeurs manquantes
                df[col] = df[col].interpolate(method='linear', limit_direction='both')
        
        # Supprimer les valeurs aberrantes
        df = self._remove_outliers(df)
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Supprime les valeurs aberrantes"""
        
        # Limites raisonnables pour la météo marocaine
        limits = {
            'temp': (-5, 55),      # -5°C à 55°C
            'humidity': (0, 100),   # 0% à 100%
            'pressure': (950, 1050), # 950 à 1050 hPa
            'wind_speed': (0, 50)   # 0 à 50 m/s
        }
        
        for col, (min_val, max_val) in limits.items():
            if col in df.columns:
                df = df[(df[col] >= min_val) & (df[col] <= max_val)]
        
        return df.reset_index(drop=True)
    
    def auto_detect_and_load_dataset(self) -> Optional[pd.DataFrame]:
        """
        Détecte et charge automatiquement un dataset dans data/raw/
        
        Returns:
            DataFrame ou None si aucun dataset trouvé
        """
        raw_dir = config.RAW_DATA_DIR
        
        # Chercher tous les fichiers CSV
        csv_files = list(raw_dir.glob("*.csv"))
        
        if not csv_files:
            print("⚠️  Aucun fichier CSV trouvé dans data/raw/")
            return None
        
        print(f"📂 {len(csv_files)} fichier(s) CSV trouvé(s):")
        for i, file in enumerate(csv_files, 1):
            size_mb = file.stat().st_size / (1024*1024)
            print(f"   {i}. {file.name} ({size_mb:.2f} MB)")
        
        # Charger le premier fichier (ou le plus gros)
        largest_file = max(csv_files, key=lambda f: f.stat().st_size)
        print(f"📊 Chargement de : {largest_file.name}")
        
        return self.load_dataset_from_csv(str(largest_file))
    
    # ============================================
    # API OPENWEATHER (Temps Réel)
    # ============================================
    
    def get_current_weather(self, city: str) -> dict:
        """Récupère la météo actuelle via API"""
        if not self.api_key:
            raise ValueError("Clé API OpenWeather non configurée")
        
        url = f"{self.base_url}/weather"
        params = {
            'q': city,
            'appid': self.api_key,
            'units': 'metric',
            'lang': 'fr'
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            return {
                'date': datetime.now(),
                'city': data['name'],
                'country': data['sys']['country'],
                'temp': data['main']['temp'],
                'temp_min': data['main']['temp_min'],
                'temp_max': data['main']['temp_max'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'wind_speed': data['wind']['speed'],
                'description': data['weather'][0]['description'],
                'icon': data['weather'][0]['icon']
            }
        except Exception as e:
            raise Exception(f"Erreur lors de la récupération: {str(e)}")
    
    def get_forecast(self, city: str, days: int = 5) -> pd.DataFrame:
        """Récupère les prévisions (max 5 jours avec API gratuite)"""
        if not self.api_key:
            raise ValueError("Clé API OpenWeather non configurée")
        
        url = f"{self.base_url}/forecast"
        params = {
            'q': city,
            'appid': self.api_key,
            'units': 'metric',
            'lang': 'fr'
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            forecasts = []
            for item in data['list']:
                forecasts.append({
                    'date': datetime.fromtimestamp(item['dt']),
                    'temp': item['main']['temp'],
                    'temp_min': item['main']['temp_min'],
                    'temp_max': item['main']['temp_max'],
                    'humidity': item['main']['humidity'],
                    'pressure': item['main']['pressure'],
                    'wind_speed': item['wind']['speed'],
                    'description': item['weather'][0]['description']
                })
            
            return pd.DataFrame(forecasts)
        except Exception as e:
            raise Exception(f"Erreur lors de la récupération: {str(e)}")
    
    # ============================================
    # DONNÉES SYNTHÉTIQUES (Backup)
    # ============================================
    
    def generate_historical_data(self, city: str, days: int = 730) -> pd.DataFrame:
        """Génère des données historiques synthétiques"""
        
        city_params = {
            'casablanca': {'base': 20, 'amplitude': 8, 'humidity': 70},
            'rabat': {'base': 19, 'amplitude': 8, 'humidity': 68},
            'marrakech': {'base': 22, 'amplitude': 12, 'humidity': 50},
            'fes': {'base': 18, 'amplitude': 10, 'humidity': 60},
            'tangier': {'base': 18, 'amplitude': 7, 'humidity': 75},
            'agadir': {'base': 21, 'amplitude': 6, 'humidity': 65},
            'meknes': {'base': 19, 'amplitude': 9, 'humidity': 62},
            'default': {'base': 20, 'amplitude': 10, 'humidity': 65}
        }
        
        params = city_params.get(city.lower(), city_params['default'])
        
        end_date = datetime.now()
        dates = [end_date - timedelta(days=i) for i in range(days)]
        dates.reverse()
        
        data = []
        for date in dates:
            day_of_year = date.timetuple().tm_yday
            seasonal_temp = params['base'] + params['amplitude'] * np.sin(
                2 * np.pi * (day_of_year - 80) / 365
            )
            
            temp = seasonal_temp + np.random.normal(0, 2)
            
            data.append({
                'date': date,
                'temp': round(temp, 1),
                'humidity': round(params['humidity'] + np.random.normal(0, 10), 1),
                'pressure': round(1013 + np.random.normal(0, 5), 1),
                'wind_speed': round(np.abs(np.random.normal(5, 3)), 1),
            })
        
        df = pd.DataFrame(data)
        df = df.sort_values('date').reset_index(drop=True)
        return df
    
    # ============================================
    # SAUVEGARDE/CHARGEMENT
    # ============================================
    
    def save_data(self, df: pd.DataFrame, filename: str):
        """Sauvegarde les données"""
        filepath = config.PROCESSED_DATA_DIR / filename
        df.to_csv(filepath, index=False)
        return filepath
    
    def load_data(self, filename: str) -> Optional[pd.DataFrame]:
        """Charge les données sauvegardées"""
        filepath = config.PROCESSED_DATA_DIR / filename
        if filepath.exists():
            return pd.read_csv(filepath, parse_dates=['date'])
        return None


# ============================================
# FONCTION DE TEST
# ============================================

def test_dataset_loading():
    """Teste le chargement de datasets"""
    collector = WeatherCollector()
    
    print("="*60)
    print("🧪 TEST DU CHARGEMENT DE DATASET")
    print("="*60)
    
    # Test 1 : Détection automatique
    print("\n1️⃣  Détection automatique de dataset...")
    df = collector.auto_detect_and_load_dataset()
    
    if df is not None:
        print(f"\n✅ Dataset chargé avec succès!")
        print(f"   - Lignes : {len(df)}")
        print(f"   - Colonnes : {list(df.columns)}")
        print(f"   - Période : {df['date'].min()} à {df['date'].max()}")
        print(f"\n📊 Aperçu des données :")
        print(df.head())
        print(f"\n📈 Statistiques :")
        print(df[['temp', 'humidity', 'pressure', 'wind_speed']].describe())
    else:
        print("❌ Aucun dataset trouvé")
        print("💡 Placez un fichier CSV dans data/raw/")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    test_dataset_loading()