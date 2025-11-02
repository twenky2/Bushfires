"""
Training script for the bushfire prediction models.

This script generates synthetic training data and trains the machine learning models.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
import os
import sys

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.fire_predictor import FirePredictor
from src.data_collector import DataCollector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_synthetic_training_data(n_samples=10000):
    """
    Generate synthetic training data for model training.
    
    In a real application, this would use historical fire data
    from databases and APIs.
    """
    logger.info(f"Generating {n_samples} synthetic training samples...")
    
    np.random.seed(42)  # For reproducibility
    
    # Generate weather features
    temperature = np.random.normal(25, 10, n_samples)  # Temperature in Celsius
    humidity = np.random.uniform(20, 90, n_samples)   # Humidity percentage
    wind_speed = np.random.uniform(0, 50, n_samples)  # Wind speed km/h
    wind_direction = np.random.uniform(0, 360, n_samples)  # Wind direction degrees
    rainfall = np.maximum(0, np.random.normal(0, 5, n_samples))  # Rainfall mm
    pressure = np.random.normal(1013, 20, n_samples)  # Pressure hPa
    
    # Generate vegetation features
    fuel_load = np.random.uniform(5, 50, n_samples)  # Fuel load tonnes/hectare
    fuel_moisture = np.random.uniform(5, 25, n_samples)  # Fuel moisture %
    canopy_height = np.random.uniform(5, 30, n_samples)  # Canopy height meters
    leaf_area_index = np.random.uniform(1, 8, n_samples)  # Leaf area index
    
    # Generate topographical features
    elevation = np.random.uniform(0, 2000, n_samples)  # Elevation meters
    slope = np.random.uniform(0, 45, n_samples)  # Slope degrees
    aspect = np.random.uniform(0, 360, n_samples)  # Aspect degrees
    terrain_roughness = np.random.uniform(0, 1, n_samples)  # Terrain roughness
    
    # Generate temporal features
    hours = np.random.randint(0, 24, n_samples)
    months = np.random.randint(1, 13, n_samples)
    days = np.random.randint(1, 29, n_samples)
    weekdays = np.random.randint(0, 7, n_samples)
    
    # Calculate seasons
    seasons = np.zeros(n_samples)
    seasons[(months >= 12) | (months <= 2)] = 0  # Summer
    seasons[(months >= 3) & (months <= 5)] = 1   # Autumn
    seasons[(months >= 6) & (months <= 8)] = 2   # Winter
    seasons[(months >= 9) & (months <= 11)] = 3  # Spring
    
    # Calculate Forest Fire Danger Index (FFDI)
    drought_factor = np.maximum(1, 10 - rainfall)
    ffdi = 2 * np.exp(
        0.987 * np.log(drought_factor) - 
        0.45 * np.log(humidity) + 
        0.0338 * temperature + 
        0.0234 * wind_speed - 
        0.0345 * rainfall
    )
    
    # Generate target variable (fire risk score 0-10)
    # Higher risk with higher temperature, lower humidity, higher wind, lower rainfall
    base_risk = (
        (temperature - 20) * 0.1 +           # Temperature effect
        (100 - humidity) * 0.05 +            # Humidity effect (inverse)
        wind_speed * 0.1 +                   # Wind effect
        -rainfall * 0.1 +                    # Rainfall effect (negative)
        fuel_load * 0.05 +                   # Fuel load effect
        -fuel_moisture * 0.1 +               # Fuel moisture effect (inverse)
        slope * 0.05 +                       # Slope effect
        ffdi * 0.3 +                         # FFDI effect
        np.random.normal(0, 0.5, n_samples)  # Random noise
    )
    
    # Add seasonal effects
    seasonal_risk = np.zeros(n_samples)
    seasonal_risk[seasons == 0] = 2.0  # Summer - higher risk
    seasonal_risk[seasons == 1] = 1.0  # Autumn - moderate risk
    seasonal_risk[seasons == 2] = -1.0 # Winter - lower risk
    seasonal_risk[seasons == 3] = 0.5  # Spring - slightly higher risk
    
    fire_risk_score = base_risk + seasonal_risk
    
    # Clamp values between 0 and 10
    fire_risk_score = np.clip(fire_risk_score, 0, 10)
    
    # Create feature matrix
    features = np.column_stack([
        temperature, humidity, wind_speed, wind_direction, rainfall, pressure, ffdi,
        fuel_load, fuel_moisture, canopy_height, leaf_area_index,
        elevation, slope, aspect, terrain_roughness,
        hours, months, days, weekdays, seasons
    ])
    
    logger.info("Synthetic training data generated successfully")
    
    return features, fire_risk_score

def train_models():
    """Train the bushfire prediction models."""
    logger.info("Starting model training...")
    
    # Generate training data
    X, y = generate_synthetic_training_data(n_samples=10000)
    
    # Initialize predictor
    predictor = FirePredictor()
    
    # Train models
    logger.info("Training machine learning models...")
    results = predictor.train_models(X, y)
    
    # Print training results
    logger.info("Training Results:")
    for model_name, metrics in results.items():
        logger.info(f"{model_name}:")
        logger.info(f"  R² Score: {metrics['r2']:.3f}")
        logger.info(f"  MSE: {metrics['mse']:.3f}")
        logger.info(f"  CV Score: {metrics['cv_mean']:.3f} ± {metrics['cv_std']:.3f}")
    
    # Save models
    model_path = "models/trained_models.pkl"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    predictor.save_models(model_path)
    
    logger.info(f"Models saved to {model_path}")
    logger.info("Model training completed successfully!")

def test_prediction():
    """Test the trained models with sample data."""
    logger.info("Testing model predictions...")
    
    # Load models
    predictor = FirePredictor()
    model_path = "models/trained_models.pkl"
    
    if os.path.exists(model_path):
        predictor.load_models(model_path)
        logger.info("Models loaded successfully")
    else:
        logger.warning("No trained models found, using default predictions")
    
    # Test with sample data
    data_collector = DataCollector()
    
    # Test locations (major Australian cities)
    test_locations = [
        (-37.8136, 144.9631, "Melbourne"),
        (-33.8688, 151.2093, "Sydney"),
        (-27.4698, 153.0251, "Brisbane"),
        (-34.9285, 138.6007, "Adelaide"),
        (-31.9505, 115.8605, "Perth")
    ]
    
    for lat, lon, city in test_locations:
        logger.info(f"\nTesting prediction for {city} ({lat}, {lon}):")
        
        try:
            # Get weather data
            weather_data = data_collector.get_weather_data(lat, lon)
            
            # Make prediction
            prediction = predictor.predict_fire_risk(lat, lon, weather_data, 72)
            
            logger.info(f"  Fire Risk Score: {prediction['fire_risk_score']}")
            logger.info(f"  Risk Level: {prediction['risk_level']}")
            logger.info(f"  Confidence: {prediction['confidence']}")
            
        except Exception as e:
            logger.error(f"  Error: {str(e)}")

if __name__ == "__main__":
    # Train models
    train_models()
    
    # Test predictions
    test_prediction()
