"""
Machine learning models for bushfire prediction.

This module contains the core machine learning models used for
predicting bushfire risk and behavior.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import os

logger = logging.getLogger(__name__)

class FirePredictor:
    """Main class for bushfire prediction using machine learning."""
    
    def __init__(self):
        """Initialize the fire predictor."""
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.is_trained = False
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the machine learning models."""
        self.models = {
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'xgboost': xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            ),
            'lightgbm': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        }
        
        # Initialize scalers for each model
        for model_name in self.models.keys():
            self.scalers[model_name] = StandardScaler()
    
    def prepare_features(self, weather_data: Dict, vegetation_data: Dict = None, 
                        topographical_data: Dict = None) -> np.ndarray:
        """
        Prepare features for model prediction.
        
        Args:
            weather_data: Weather data dictionary
            vegetation_data: Vegetation data dictionary (optional)
            topographical_data: Topographical data dictionary (optional)
            
        Returns:
            Feature array for prediction
        """
        features = []
        
        # Weather features
        weather_features = [
            weather_data.get('temperature', 0),
            weather_data.get('humidity', 0),
            weather_data.get('wind_speed', 0),
            weather_data.get('wind_direction', 0),
            weather_data.get('rainfall', 0),
            weather_data.get('pressure', 0),
            weather_data.get('fire_danger_index', 0)
        ]
        features.extend(weather_features)
        
        # Vegetation features (if available)
        if vegetation_data:
            vegetation_features = [
                vegetation_data.get('fuel_load', 0),
                vegetation_data.get('fuel_moisture', 0),
                vegetation_data.get('canopy_height', 0),
                vegetation_data.get('leaf_area_index', 0)
            ]
            features.extend(vegetation_features)
        else:
            # Use default values if no vegetation data
            features.extend([0, 0, 0, 0])
        
        # Topographical features (if available)
        if topographical_data:
            topographical_features = [
                topographical_data.get('elevation', 0),
                topographical_data.get('slope', 0),
                topographical_data.get('aspect', 0),
                topographical_data.get('terrain_roughness', 0)
            ]
            features.extend(topographical_features)
        else:
            # Use default values if no topographical data
            features.extend([0, 0, 0, 0])
        
        # Temporal features
        now = datetime.now()
        temporal_features = [
            now.hour,
            now.month,
            now.day,
            now.weekday(),
            self._get_season(now.month)
        ]
        features.extend(temporal_features)
        
        return np.array(features).reshape(1, -1)
    
    def _get_season(self, month: int) -> int:
        """Get season as integer (0=Summer, 1=Autumn, 2=Winter, 3=Spring)."""
        if month in [12, 1, 2]:
            return 0  # Summer
        elif month in [3, 4, 5]:
            return 1  # Autumn
        elif month in [6, 7, 8]:
            return 2  # Winter
        else:
            return 3  # Spring
    
    def train_models(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Train all models on the provided data.
        
        Args:
            X: Feature matrix
            y: Target values
            
        Returns:
            Dictionary containing training results
        """
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            results = {}
            
            for model_name, model in self.models.items():
                logger.info(f"Training {model_name}...")
                
                # Scale features
                scaler = self.scalers[model_name]
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_scaled)
                
                # Calculate metrics
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                # Cross-validation score
                cv_scores = cross_val_score(
                    model, X_train_scaled, y_train, cv=5, scoring='r2'
                )
                
                results[model_name] = {
                    'mse': mse,
                    'r2': r2,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std()
                }
                
                logger.info(f"{model_name} - R²: {r2:.3f}, MSE: {mse:.3f}")
            
            self.is_trained = True
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]
            
            return results
            
        except Exception as e:
            logger.error(f"Error training models: {str(e)}")
            raise
    
    def predict_fire_risk(self, latitude: float, longitude: float, 
                         weather_data: Dict, prediction_hours: int = 72) -> Dict:
        """
        Predict fire risk for a location.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
            weather_data: Current weather data
            prediction_hours: Hours ahead to predict
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            if not self.is_trained:
                # Use default model if not trained
                logger.warning("Models not trained, using default predictions")
                return self._get_default_prediction(weather_data, prediction_hours)
            
            # Prepare features
            features = self.prepare_features(weather_data)
            
            predictions = {}
            
            for model_name, model in self.models.items():
                # Scale features
                scaler = self.scalers[model_name]
                features_scaled = scaler.transform(features)
                
                # Make prediction
                prediction = model.predict(features_scaled)[0]
                predictions[model_name] = prediction
            
            # Calculate ensemble prediction
            ensemble_prediction = np.mean(list(predictions.values()))
            
            # Determine risk level
            risk_level = self._determine_risk_level(ensemble_prediction)
            
            return {
                'fire_risk_score': round(ensemble_prediction, 3),
                'risk_level': risk_level,
                'individual_predictions': predictions,
                'confidence': self._calculate_confidence(predictions),
                'prediction_hours': prediction_hours,
                'timestamp': datetime.now().isoformat(),
                'location': {
                    'latitude': latitude,
                    'longitude': longitude
                }
            }
            
        except Exception as e:
            logger.error(f"Error predicting fire risk: {str(e)}")
            raise
    
    def _get_default_prediction(self, weather_data: Dict, prediction_hours: int) -> Dict:
        """Get default prediction when models are not trained."""
        # Simple heuristic-based prediction
        ffdi = weather_data.get('fire_danger_index', 0)
        temperature = weather_data.get('temperature', 20)
        humidity = weather_data.get('humidity', 50)
        wind_speed = weather_data.get('wind_speed', 10)
        
        # Calculate risk score based on weather conditions
        risk_score = (
            ffdi * 0.4 +
            (temperature - 20) * 0.1 +
            (100 - humidity) * 0.1 +
            wind_speed * 0.1 +
            np.random.normal(0, 0.1)  # Add some randomness
        )
        
        risk_score = max(0, min(10, risk_score))  # Clamp between 0 and 10
        
        return {
            'fire_risk_score': round(risk_score, 3),
            'risk_level': self._determine_risk_level(risk_score),
            'individual_predictions': {'default': risk_score},
            'confidence': 0.5,  # Low confidence for default model
            'prediction_hours': prediction_hours,
            'timestamp': datetime.now().isoformat(),
            'note': 'Using default heuristic model - train models for better accuracy'
        }
    
    def _determine_risk_level(self, risk_score: float) -> str:
        """Determine risk level based on risk score."""
        if risk_score < 2:
            return 'Very Low'
        elif risk_score < 4:
            return 'Low'
        elif risk_score < 6:
            return 'Moderate'
        elif risk_score < 8:
            return 'High'
        else:
            return 'Extreme'
    
    def _calculate_confidence(self, predictions: Dict) -> float:
        """Calculate confidence based on prediction variance."""
        if len(predictions) < 2:
            return 0.5
        
        values = list(predictions.values())
        variance = np.var(values)
        
        # Lower variance = higher confidence
        confidence = max(0.1, min(1.0, 1.0 - variance))
        return round(confidence, 3)
    
    def save_models(self, filepath: str):
        """Save trained models to disk."""
        try:
            model_data = {
                'models': self.models,
                'scalers': self.scalers,
                'feature_names': self.feature_names,
                'is_trained': self.is_trained,
                'timestamp': datetime.now().isoformat()
            }
            
            joblib.dump(model_data, filepath)
            logger.info(f"Models saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving models: {str(e)}")
            raise
    
    def load_models(self, filepath: str):
        """Load trained models from disk."""
        try:
            if not os.path.exists(filepath):
                logger.warning(f"Model file {filepath} not found")
                return
            
            model_data = joblib.load(filepath)
            
            self.models = model_data['models']
            self.scalers = model_data['scalers']
            self.feature_names = model_data['feature_names']
            self.is_trained = model_data['is_trained']
            
            logger.info(f"Models loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            raise
