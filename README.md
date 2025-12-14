# 🌦️ Weather Prediction with streamlit

Application de prédiction météorologique utilisant le Machine Learning et l'API OpenWeatherMap.

## 📋 Description

Ce projet collecte des données météorologiques en temps réel via l'API OpenWeatherMap, entraîne un modèle de Machine Learning pour prédire les conditions météorologiques futures, et fournit des prédictions précises basées sur les données historiques.

## 🚀 Fonctionnalités

- **Collecte de données en temps réel** depuis OpenWeatherMap API
- **Modèle de Machine Learning** pour la prédiction météorologique
- **Prédictions multi-paramètres** : température, humidité, pression, etc.
- **Interface Streamlit** pour la visualisation interactive
- **Stockage des données** pour l'entraînement continu

## 🛠️ Technologies utilisées

- **Python 3.x**
- **TensorFlow/Keras** - Modèle de deep learning
- **Pandas & NumPy** - Manipulation des données
- **Streamlit** - Interface utilisateur
- **OpenWeatherMap API** - Source de données météorologiques
- **scikit-learn** - Prétraitement des données
📦 Installation
1. Clonez le repository
```bash
git clone https://github.com/yaseminly/weatherPrediction_streamlit.git
cd weatherPrediction_streamlit
```

### 2. Créez un environnement virtuel
```bash
python -m venv venv
```
. Activez l'environnement virtuel

**Windows :**
```bash
venv\Scripts\activate
```

**Linux/Mac :**
```bash
source venv/bin/activate
```

### 4. Installez les dépendances
```bash
pip install -r requirements.txt
```

### 5. Configuration

Créez un fichier `.env` à la racine du projet et ajoutez votre clé API OpenWeatherMap :
```env
OPENWEATHER_API_KEY=votre_cle_api_ici
```
🎯 Utilisation

### 1. Collecter les données
```bash
python data_collector.py
```

### 2. Entraîner le modèle
```bash
python ml_model.py
```

### 3. Lancer l'application Streamlit
```bash
streamlit run app.py

👤 Auteur

**Yasmine Laanaya**
- GitHub: [@yaseminly](https://github.com/yaseminly)

