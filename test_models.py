"""
Test and validation script for bushfire prediction models.

This script performs comprehensive testing of the prediction models
including accuracy, reliability, and edge case handling.
"""

import numpy as np
import sys
import os
from datetime import datetime
import logging

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.fire_predictor import FirePredictor
from src.data_collector import DataCollector
from src.utils.config import Config

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class ModelValidator:
    """Validates and tests the bushfire prediction models."""
    
    def __init__(self):
        """Initialize the validator."""
        self.predictor = FirePredictor()
        self.data_collector = DataCollector()
        self.config = Config()
        self.test_results = {
            'passed': 0,
            'failed': 0,
            'warnings': 0,
            'tests': []
        }
    
    def assert_test(self, condition: bool, test_name: str, error_msg: str = None):
        """Assert a test condition."""
        if condition:
            self.test_results['passed'] += 1
            self.test_results['tests'].append({
                'name': test_name,
                'status': 'PASSED',
                'message': 'Test passed successfully'
            })
            logger.info(f"✓ PASSED: {test_name}")
        else:
            self.test_results['failed'] += 1
            self.test_results['tests'].append({
                'name': test_name,
                'status': 'FAILED',
                'message': error_msg or 'Test failed'
            })
            logger.error(f"✗ FAILED: {test_name} - {error_msg}")
    
    def warn(self, test_name: str, message: str):
        """Record a warning."""
        self.test_results['warnings'] += 1
        self.test_results['tests'].append({
            'name': test_name,
            'status': 'WARNING',
            'message': message
        })
        logger.warning(f"⚠ WARNING: {test_name} - {message}")
    
    def test_model_loading(self):
        """Test if models can be loaded."""
        logger.info("\n" + "="*60)
        logger.info("TEST 1: Model Loading")
        logger.info("="*60)
        
        model_path = "models/trained_models.pkl"
        
        if not os.path.exists(model_path):
            self.assert_test(False, "Model file exists", 
                           f"Model file not found at {model_path}. Run train_models.py first.")
            return False
        
        try:
            self.predictor.load_models(model_path)
            self.assert_test(True, "Models loaded successfully")
            self.assert_test(self.predictor.is_trained, "Models are trained")
            return True
        except Exception as e:
            self.assert_test(False, "Model loading", f"Error: {str(e)}")
            return False
    
    def test_prediction_range(self):
        """Test that predictions are within valid range (0-10)."""
        logger.info("\n" + "="*60)
        logger.info("TEST 2: Prediction Range Validation")
        logger.info("="*60)
        
        test_locations = [
            (-37.8136, 144.9631, "Melbourne"),
            (-33.8688, 151.2093, "Sydney"),
            (-27.4698, 153.0251, "Brisbane"),
        ]
        
        for lat, lon, city in test_locations:
            try:
                weather_data = self.data_collector.get_weather_data(lat, lon)
                prediction = self.predictor.predict_fire_risk(lat, lon, weather_data, 72)
                
                risk_score = prediction['fire_risk_score']
                
                self.assert_test(
                    0 <= risk_score <= 10,
                    f"Risk score in valid range for {city}",
                    f"Risk score {risk_score} is outside valid range [0, 10]"
                )
                
                # Check risk level is valid
                valid_levels = ['Very Low', 'Low', 'Moderate', 'High', 'Extreme']
                self.assert_test(
                    prediction['risk_level'] in valid_levels,
                    f"Valid risk level for {city}",
                    f"Invalid risk level: {prediction['risk_level']}"
                )
                
                # Check confidence is in valid range
                confidence = prediction['confidence']
                self.assert_test(
                    0 <= confidence <= 1,
                    f"Confidence in valid range for {city}",
                    f"Confidence {confidence} is outside valid range [0, 1]"
                )
                
            except Exception as e:
                self.assert_test(False, f"Prediction for {city}", f"Error: {str(e)}")
    
    def test_coordinate_validation(self):
        """Test coordinate validation."""
        logger.info("\n" + "="*60)
        logger.info("TEST 3: Coordinate Validation")
        logger.info("="*60)
        
        # Test valid Australian coordinates
        valid_locations = [
            (-37.8136, 144.9631),  # Melbourne
            (-33.8688, 151.2093),  # Sydney
        ]
        
        for lat, lon in valid_locations:
            try:
                self.data_collector.get_weather_data(lat, lon)
                self.assert_test(True, f"Valid coordinates accepted ({lat}, {lon})")
            except Exception as e:
                self.assert_test(False, f"Valid coordinates ({lat}, {lon})", str(e))
        
        # Test invalid coordinates (outside Australia)
        invalid_locations = [
            (40.7128, -74.0060),   # New York
            (51.5074, -0.1278),    # London
        ]
        
        for lat, lon in invalid_locations:
            try:
                self.data_collector.get_weather_data(lat, lon)
                self.warn(f"Invalid coordinates ({lat}, {lon})", 
                         "Should have been rejected but were accepted")
            except ValueError:
                self.assert_test(True, f"Invalid coordinates rejected ({lat}, {lon})")
            except Exception as e:
                self.warn(f"Invalid coordinates ({lat}, {lon})", 
                         f"Unexpected error: {str(e)}")
    
    def test_model_consistency(self):
        """Test that models produce consistent results."""
        logger.info("\n" + "="*60)
        logger.info("TEST 4: Model Consistency")
        logger.info("="*60)
        
        lat, lon = -37.8136, 144.9631  # Melbourne
        
        # Get weather data once
        weather_data = self.data_collector.get_weather_data(lat, lon)
        
        # Make multiple predictions with same data
        predictions = []
        for i in range(5):
            prediction = self.predictor.predict_fire_risk(lat, lon, weather_data.copy(), 72)
            predictions.append(prediction['fire_risk_score'])
        
        # Calculate variance
        variance = np.var(predictions)
        std_dev = np.std(predictions)
        
        # Models should be deterministic (variance should be very low)
        self.assert_test(
            variance < 0.01,
            "Model consistency (deterministic)",
            f"High variance in predictions: {variance:.6f} (std: {std_dev:.6f})"
        )
        
        if variance >= 0.01:
            logger.info(f"Predictions: {predictions}")
    
    def test_feature_preparation(self):
        """Test feature preparation."""
        logger.info("\n" + "="*60)
        logger.info("TEST 5: Feature Preparation")
        logger.info("="*60)
        
        weather_data = {
            'temperature': 30,
            'humidity': 40,
            'wind_speed': 25,
            'wind_direction': 180,
            'rainfall': 0,
            'pressure': 1013,
            'fire_danger_index': 5.5
        }
        
        try:
            features = self.predictor.prepare_features(weather_data)
            
            # Check feature shape
            self.assert_test(
                features.shape[1] > 0,
                "Features have correct shape",
                f"Invalid feature shape: {features.shape}"
            )
            
            # Check no NaN values
            self.assert_test(
                not np.isnan(features).any(),
                "No NaN values in features",
                "NaN values found in features"
            )
            
            # Check no infinite values
            self.assert_test(
                np.isfinite(features).all(),
                "No infinite values in features",
                "Infinite values found in features"
            )
            
            logger.info(f"Feature array shape: {features.shape}")
            logger.info(f"Feature values range: [{features.min():.2f}, {features.max():.2f}]")
            
        except Exception as e:
            self.assert_test(False, "Feature preparation", f"Error: {str(e)}")
    
    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        logger.info("\n" + "="*60)
        logger.info("TEST 6: Edge Cases")
        logger.info("="*60)
        
        lat, lon = -37.8136, 144.9631
        
        # Test extreme weather conditions
        extreme_conditions = [
            {
                'name': 'Extreme heat, low humidity',
                'temperature': 45,
                'humidity': 10,
                'wind_speed': 40,
                'wind_direction': 180,
                'rainfall': 0,
                'pressure': 1000,
            },
            {
                'name': 'Cool, high humidity',
                'temperature': 15,
                'humidity': 90,
                'wind_speed': 5,
                'wind_direction': 90,
                'rainfall': 20,
                'pressure': 1020,
            }
        ]
        
        for condition in extreme_conditions:
            try:
                weather_data = condition.copy()
                weather_data.pop('name')
                weather_data['fire_danger_index'] = self.data_collector._calculate_fire_danger_index(weather_data)
                weather_data['timestamp'] = datetime.now().isoformat()
                weather_data['latitude'] = lat
                weather_data['longitude'] = lon
                
                prediction = self.predictor.predict_fire_risk(lat, lon, weather_data, 72)
                
                # Extreme conditions should produce valid predictions
                self.assert_test(
                    0 <= prediction['fire_risk_score'] <= 10,
                    f"Edge case: {condition['name']}",
                    f"Invalid risk score: {prediction['fire_risk_score']}"
                )
                
                logger.info(f"{condition['name']}: Risk Score = {prediction['fire_risk_score']:.2f}")
                
            except Exception as e:
                self.assert_test(False, f"Edge case: {condition['name']}", str(e))
    
    def test_prediction_horizons(self):
        """Test different prediction horizons."""
        logger.info("\n" + "="*60)
        logger.info("TEST 7: Prediction Horizons")
        logger.info("="*60)
        
        lat, lon = -37.8136, 144.9631
        weather_data = self.data_collector.get_weather_data(lat, lon)
        
        horizons = [24, 48, 72, 168]  # 1 day, 2 days, 3 days, 1 week
        
        for hours in horizons:
            try:
                prediction = self.predictor.predict_fire_risk(lat, lon, weather_data, hours)
                
                self.assert_test(
                    prediction['prediction_hours'] == hours,
                    f"Prediction horizon {hours} hours",
                    f"Expected {hours} hours, got {prediction['prediction_hours']}"
                )
                
                logger.info(f"{hours}h horizon: Risk = {prediction['fire_risk_score']:.2f}")
                
            except Exception as e:
                self.assert_test(False, f"Prediction horizon {hours} hours", str(e))
    
    def print_summary(self):
        """Print test summary."""
        logger.info("\n" + "="*60)
        logger.info("TEST SUMMARY")
        logger.info("="*60)
        
        total = self.test_results['passed'] + self.test_results['failed']
        pass_rate = (self.test_results['passed'] / total * 100) if total > 0 else 0
        
        logger.info(f"Total Tests: {total}")
        logger.info(f"Passed: {self.test_results['passed']} ({pass_rate:.1f}%)")
        logger.info(f"Failed: {self.test_results['failed']}")
        logger.info(f"Warnings: {self.test_results['warnings']}")
        
        if self.test_results['failed'] > 0:
            logger.info("\nFailed Tests:")
            for test in self.test_results['tests']:
                if test['status'] == 'FAILED':
                    logger.error(f"  - {test['name']}: {test['message']}")
        
        if self.test_results['warnings'] > 0:
            logger.info("\nWarnings:")
            for test in self.test_results['tests']:
                if test['status'] == 'WARNING':
                    logger.warning(f"  - {test['name']}: {test['message']}")
        
        logger.info("\n" + "="*60)
        
        if self.test_results['failed'] == 0:
            logger.info("✓ ALL TESTS PASSED!")
            return True
        else:
            logger.error("✗ SOME TESTS FAILED")
            return False

def main():
    """Run all validation tests."""
    logger.info("="*60)
    logger.info("BUSHFIRE PREDICTION MODEL VALIDATION")
    logger.info("="*60)
    
    validator = ModelValidator()
    
    # Run all tests
    if validator.test_model_loading():
        validator.test_prediction_range()
        validator.test_coordinate_validation()
        validator.test_model_consistency()
        validator.test_feature_preparation()
        validator.test_edge_cases()
        validator.test_prediction_horizons()
    
    # Print summary
    success = validator.print_summary()
    
    return 0 if success else 1

if __name__ == "__main__":
    exit(main())
