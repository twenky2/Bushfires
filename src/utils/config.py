"""
Configuration management for the bushfire prediction app.
"""

import os
from dotenv import load_dotenv

class Config:
    """Configuration class for the application."""
    
    def __init__(self):
        """Initialize configuration from environment variables."""
        load_dotenv()
        
        # API Keys
        self.bom_api_key = os.getenv('BOM_API_KEY', '')
        self.csiro_api_key = os.getenv('CSIRO_API_KEY', '')
        
        # Database
        self.database_url = os.getenv('DATABASE_URL', 'sqlite:///bushfire_data.db')
        
        # Refresh intervals (in hours)
        self.weather_refresh_interval = int(os.getenv('WEATHER_REFRESH_INTERVAL', '6'))
        self.fire_data_refresh_interval = int(os.getenv('FIRE_DATA_REFRESH_INTERVAL', '24'))
        
        # Model configuration
        self.model_retrain_interval = int(os.getenv('MODEL_RETRAIN_INTERVAL', '168'))
        self.prediction_horizon = int(os.getenv('PREDICTION_HORIZON', '72'))
        
        # Data sources
        self.bom_base_url = "http://www.bom.gov.au"
        self.csiro_base_url = "https://www.csiro.au"
        
        # Australian coordinates bounds
        self.australia_bounds = {
            'min_lat': -43.643611,
            'max_lat': -10.668056,
            'min_lon': 113.338953,
            'max_lon': 153.569469
        }
    
    def get_flask_config(self):
        """Get Flask-specific configuration."""
        return {
            'SECRET_KEY': os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production'),
            'DEBUG': os.getenv('FLASK_DEBUG', 'True').lower() == 'true',
            'ENV': os.getenv('FLASK_ENV', 'development')
        }
    
    def is_valid_australian_location(self, latitude, longitude):
        """Check if coordinates are within Australian bounds."""
        bounds = self.australia_bounds
        return (bounds['min_lat'] <= latitude <= bounds['max_lat'] and
                bounds['min_lon'] <= longitude <= bounds['max_lon'])
