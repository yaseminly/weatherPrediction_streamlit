"""
Modèle LSTM pour la prédiction météorologique
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
import joblib
import json
from pathlib import Path
import config


class WeatherLSTM:
    """Modèle LSTM pour prédire la température"""
    
    def __init__(self):
        self.model = None
        self.scaler = MinMaxScaler()
        self.sequence_length = config.SEQUENCE_LENGTH
        self.prediction_days = config.PREDICTION_DAYS
        self.features = config.FEATURES
        self.history = None
    
    def build_model(self):
        """Construit l'architecture du modèle LSTM"""
        n_features = len(self.features)
        
        model = keras.Sequential([
            # Première couche LSTM
            layers.LSTM(
                config.LSTM_UNITS[0], 
                return_sequences=True,
                input_shape=(self.sequence_length, n_features)
            ),
            layers.Dropout(config.DROPOUT_RATE),
            
            # Deuxième couche LSTM
            layers.LSTM(config.LSTM_UNITS[1], return_sequences=True),
            layers.Dropout(config.DROPOUT_RATE),
            
            # Troisième couche LSTM
            layers.LSTM(config.LSTM_UNITS[2], return_sequences=False),
            layers.Dropout(config.DROPOUT_RATE),
            
            # Couches Dense
            layers.Dense(config.DENSE_UNITS[0], activation='relu'),
            layers.Dropout(config.DROPOUT_RATE),
            layers.Dense(config.DENSE_UNITS[1], activation='relu'),
            
            # Sortie : prédiction pour N jours
            layers.Dense(self.prediction_days)
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        self.model = model
        return model
    
    def prepare_data(self, df: pd.DataFrame):
        """Prépare les données pour l'entraînement"""
        # S'assurer que les colonnes existent
        for feature in self.features:
            if feature not in df.columns:
                raise ValueError(f"Feature manquante: {feature}")
        
        # Extraire les features
        data = df[self.features].values
        
        # Normalisation
        scaled_data = self.scaler.fit_transform(data)
        
        # Créer les séquences
        X, y = [], []
        
        for i in range(len(scaled_data) - self.sequence_length - self.prediction_days):
            X.append(scaled_data[i:i + self.sequence_length])
            # y contient les températures des N prochains jours
            y.append(scaled_data[i + self.sequence_length:
                                 i + self.sequence_length + self.prediction_days, 0])
        
        return np.array(X), np.array(y)
    
    def train(self, df: pd.DataFrame, epochs: int = None, batch_size: int = None):
        """Entraîne le modèle"""
        if epochs is None:
            epochs = config.EPOCHS
        if batch_size is None:
            batch_size = config.BATCH_SIZE
        
        print(f"🎯 Préparation des données...")
        X, y = self.prepare_data(df)
        
        print(f"📊 Données préparées:")
        print(f"   - Échantillons: {len(X)}")
        print(f"   - Forme X: {X.shape}")
        print(f"   - Forme y: {y.shape}")
        
        # Construire le modèle si nécessaire
        if self.model is None:
            print(f"🏗️  Construction du modèle...")
            self.build_model()
        
        print(f"\n📈 Résumé du modèle:")
        self.model.summary()
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
        
        # Entraînement
        print(f"\n🚀 Début de l'entraînement...")
        print(f"   - Epochs: {epochs}")
        print(f"   - Batch size: {batch_size}")
        print(f"   - Validation split: {config.VALIDATION_SPLIT}")
        
        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=config.VALIDATION_SPLIT,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        # Calculer les métriques finales
        final_metrics = {
            'train_loss': float(self.history.history['loss'][-1]),
            'train_mae': float(self.history.history['mae'][-1]),
            'val_loss': float(self.history.history['val_loss'][-1]),
            'val_mae': float(self.history.history['val_mae'][-1]),
            'epochs_completed': len(self.history.history['loss']),
            'samples_trained': len(X)
        }
        
        print(f"\n✅ Entraînement terminé!")
        print(f"   - Loss finale: {final_metrics['train_loss']:.4f}")
        print(f"   - MAE finale: {final_metrics['train_mae']:.4f}°C")
        print(f"   - Val Loss: {final_metrics['val_loss']:.4f}")
        print(f"   - Val MAE: {final_metrics['val_mae']:.4f}°C")
        
        return final_metrics
    
    def predict(self, recent_data: pd.DataFrame) -> np.ndarray:
        """Fait une prédiction"""
        if self.model is None:
            raise ValueError("Le modèle n'est pas entraîné. Appelez train() d'abord.")
        
        # Extraire les features
        data = recent_data[self.features].values
        
        # Prendre les N derniers jours
        if len(data) < self.sequence_length:
            raise ValueError(f"Besoin d'au moins {self.sequence_length} jours de données")
        
        data = data[-self.sequence_length:]
        
        # Normaliser
        scaled_data = self.scaler.transform(data)
        
        # Reshape pour le modèle
        X = scaled_data.reshape(1, self.sequence_length, len(self.features))
        
        # Prédiction
        prediction_scaled = self.model.predict(X, verbose=0)[0]
        
        # Dénormaliser (uniquement la température)
        dummy = np.zeros((len(prediction_scaled), len(self.features)))
        dummy[:, 0] = prediction_scaled
        denormalized = self.scaler.inverse_transform(dummy)
        
        return denormalized[:, 0]
    
    def save_model(self, model_path: str = None, scaler_path: str = None):
        """Sauvegarde le modèle et le scaler"""
        if model_path is None:
            model_path = config.MODEL_PATH
        if scaler_path is None:
            scaler_path = config.SCALER_PATH
        
        # Sauvegarder le modèle
        self.model.save(model_path)
        print(f"💾 Modèle sauvegardé: {model_path}")
        
        # Sauvegarder le scaler
        joblib.dump(self.scaler, scaler_path)
        print(f"💾 Scaler sauvegardé: {scaler_path}")
        
        # Sauvegarder l'historique
        if self.history:
            history_data = {
                'loss': [float(x) for x in self.history.history['loss']],
                'mae': [float(x) for x in self.history.history['mae']],
                'val_loss': [float(x) for x in self.history.history['val_loss']],
                'val_mae': [float(x) for x in self.history.history['val_mae']]
            }
            with open(config.HISTORY_PATH, 'w') as f:
                json.dump(history_data, f)
            print(f"💾 Historique sauvegardé: {config.HISTORY_PATH}")
    
    def load_model(self, model_path: str = None, scaler_path: str = None):
        """Charge un modèle sauvegardé"""
        if model_path is None:
            model_path = config.MODEL_PATH
        if scaler_path is None:
            scaler_path = config.SCALER_PATH
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Modèle introuvable: {model_path}")
        
        self.model = keras.models.load_model(model_path)
        print(f"✅ Modèle chargé: {model_path}")
        
        if Path(scaler_path).exists():
            self.scaler = joblib.load(scaler_path)
            print(f"✅ Scaler chargé: {scaler_path}")
        
        # Charger l'historique si disponible
        if Path(config.HISTORY_PATH).exists():
            with open(config.HISTORY_PATH, 'r') as f:
                history_data = json.load(f)
            print(f"✅ Historique chargé")
            return history_data
        
        return None
    
    def evaluate(self, df: pd.DataFrame):
        """Évalue le modèle sur des données de test"""
        X, y = self.prepare_data(df)
        
        results = self.model.evaluate(X, y, verbose=0)
        
        metrics = {
            'loss': float(results[0]),
            'mae': float(results[1]),
            'mse': float(results[2])
        }
        
        print(f"\n📊 Évaluation du modèle:")
        print(f"   - Loss: {metrics['loss']:.4f}")
        print(f"   - MAE: {metrics['mae']:.4f}°C")
        print(f"   - MSE: {metrics['mse']:.4f}")
        
        return metrics


# Test du modèle
if __name__ == "__main__":
    from data_collector import WeatherCollector
    
    print("="*60)
    print("🧪 TEST DU MODÈLE LSTM")
    print("="*60)
    
    # Générer des données de test
    print("\n📊 Génération de données de test...")
    collector = WeatherCollector()
    df = collector.generate_historical_data("Casablanca", days=400)
    print(f"✅ {len(df)} jours générés")
    
    # Créer et entraîner le modèle
    print("\n🤖 Création du modèle...")
    model = WeatherLSTM()
    
    print("\n🎯 Entraînement (version rapide pour test)...")
    metrics = model.train(df, epochs=5, batch_size=32)
    
    # Faire une prédiction
    print("\n🔮 Test de prédiction...")
    predictions = model.predict(df.tail(60))
    print(f"✅ Prédictions pour les {len(predictions)} prochains jours:")
    for i, temp in enumerate(predictions, 1):
        print(f"   Jour {i}: {temp:.1f}°C")
    
    # Sauvegarder
    print("\n💾 Sauvegarde du modèle...")
    model.save_model()
    
    print("\n" + "="*60)
    print("✅ Test terminé avec succès!")
    print("="*60)