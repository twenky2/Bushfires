"""
Australian Bushfire Prediction App

Main application entry point for the bushfire prediction system.
"""

import os
import sys
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import logging
from datetime import datetime, timedelta

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_collector import DataCollector
from src.models.fire_predictor import FirePredictor
from src.utils.config import Config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__)
    CORS(app)
    
    # Load configuration
    config = Config()
    app.config.update(config.get_flask_config())
    
    # Initialize components
    data_collector = DataCollector()
    fire_predictor = FirePredictor()
    
    @app.route('/')
    def index():
        """Main dashboard page."""
        return render_template('index.html')
    
    @app.route('/api/predict', methods=['POST'])
    def predict_fire_risk():
        """API endpoint for fire risk prediction."""
        try:
            data = request.get_json()
            
            # Extract parameters
            latitude = data.get('latitude')
            longitude = data.get('longitude')
            prediction_hours = data.get('hours', 72)  # Default 3 days
            
            if not latitude or not longitude:
                return jsonify({'error': 'Latitude and longitude are required'}), 400
            
            # Get current weather data
            weather_data = data_collector.get_weather_data(latitude, longitude)
            
            # Make prediction
            prediction = fire_predictor.predict_fire_risk(
                latitude, longitude, weather_data, prediction_hours
            )
            
            return jsonify({
                'success': True,
                'prediction': prediction,
                'timestamp': datetime.now().isoformat()
            })
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/weather/<float:lat>/<float:lon>')
    def get_weather(lat, lon):
        """Get current weather data for a location."""
        try:
            weather_data = data_collector.get_weather_data(lat, lon)
            return jsonify({
                'success': True,
                'weather': weather_data,
                'timestamp': datetime.now().isoformat()
            })
        except Exception as e:
            logger.error(f"Weather data error: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/fire-history/<float:lat>/<float:lon>')
    def get_fire_history(lat, lon):
        """Get historical fire data for a location."""
        try:
            fire_history = data_collector.get_fire_history(lat, lon)
            return jsonify({
                'success': True,
                'fire_history': fire_history,
                'timestamp': datetime.now().isoformat()
            })
        except Exception as e:
            logger.error(f"Fire history error: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/health')
    def health_check():
        """Health check endpoint."""
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'version': '1.0.0'
        })
    
    return app

if __name__ == '__main__':
    app = create_app()
    logger.info("Starting Australian Bushfire Prediction App")
    # Use localhost only for security (no network access needed)
    app.run(debug=True, host='127.0.0.1', port=5000)
