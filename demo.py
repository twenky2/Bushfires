"""
Demo script to showcase the bushfire prediction app functionality.
"""

import requests
import json
import time
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_api_endpoints():
    """Test the API endpoints of the bushfire prediction app."""
    
    base_url = "http://localhost:5000"
    
    # Test health check
    logger.info("Testing health check endpoint...")
    try:
        response = requests.get(f"{base_url}/api/health")
        if response.status_code == 200:
            logger.info("✓ Health check passed")
            logger.info(f"  Response: {response.json()}")
        else:
            logger.error(f"✗ Health check failed: {response.status_code}")
    except Exception as e:
        logger.error(f"✗ Health check error: {str(e)}")
    
    # Test weather endpoint
    logger.info("\nTesting weather endpoint...")
    try:
        response = requests.get(f"{base_url}/api/weather/-37.8136/144.9631")
        if response.status_code == 200:
            logger.info("✓ Weather endpoint working")
            weather_data = response.json()
            logger.info(f"  Temperature: {weather_data['weather']['temperature']:.1f}°C")
            logger.info(f"  Humidity: {weather_data['weather']['humidity']:.1f}%")
            logger.info(f"  Wind Speed: {weather_data['weather']['wind_speed']:.1f} km/h")
            logger.info(f"  Fire Danger Index: {weather_data['weather']['fire_danger_index']:.2f}")
        else:
            logger.error(f"✗ Weather endpoint failed: {response.status_code}")
    except Exception as e:
        logger.error(f"✗ Weather endpoint error: {str(e)}")
    
    # Test fire history endpoint
    logger.info("\nTesting fire history endpoint...")
    try:
        response = requests.get(f"{base_url}/api/fire-history/-37.8136/144.9631")
        if response.status_code == 200:
            logger.info("✓ Fire history endpoint working")
            fire_data = response.json()
            logger.info(f"  Found {len(fire_data['fire_history'])} historical fire events")
        else:
            logger.error(f"✗ Fire history endpoint failed: {response.status_code}")
    except Exception as e:
        logger.error(f"✗ Fire history endpoint error: {str(e)}")
    
    # Test prediction endpoint
    logger.info("\nTesting prediction endpoint...")
    test_locations = [
        (-37.8136, 144.9631, "Melbourne"),
        (-33.8688, 151.2093, "Sydney"),
        (-27.4698, 153.0251, "Brisbane")
    ]
    
    for lat, lon, city in test_locations:
        logger.info(f"\nTesting prediction for {city}...")
        try:
            payload = {
                "latitude": lat,
                "longitude": lon,
                "hours": 72
            }
            
            response = requests.post(
                f"{base_url}/api/predict",
                headers={"Content-Type": "application/json"},
                data=json.dumps(payload)
            )
            
            if response.status_code == 200:
                logger.info(f"✓ Prediction successful for {city}")
                prediction = response.json()['prediction']
                logger.info(f"  Fire Risk Score: {prediction['fire_risk_score']}")
                logger.info(f"  Risk Level: {prediction['risk_level']}")
                logger.info(f"  Confidence: {prediction['confidence']}")
            else:
                logger.error(f"✗ Prediction failed for {city}: {response.status_code}")
                logger.error(f"  Error: {response.json().get('error', 'Unknown error')}")
                
        except Exception as e:
            logger.error(f"✗ Prediction error for {city}: {str(e)}")
        
        time.sleep(1)  # Small delay between requests

def demo_prediction_scenarios():
    """Demonstrate different prediction scenarios."""
    
    logger.info("\n" + "="*50)
    logger.info("DEMO: Different Fire Risk Scenarios")
    logger.info("="*50)
    
    base_url = "http://localhost:5000"
    
    # Scenario 1: High risk conditions
    logger.info("\nScenario 1: High Risk Conditions")
    logger.info("High temperature, low humidity, strong winds, no rain")
    
    # Scenario 2: Low risk conditions  
    logger.info("\nScenario 2: Low Risk Conditions")
    logger.info("Moderate temperature, high humidity, light winds, recent rain")
    
    # Scenario 3: Moderate risk conditions
    logger.info("\nScenario 3: Moderate Risk Conditions")
    logger.info("Average conditions with some fire risk factors")
    
    logger.info("\nNote: In a real implementation, you would modify the weather data")
    logger.info("to simulate different scenarios. The current demo uses mock data.")

def print_usage_instructions():
    """Print instructions for using the app."""
    
    logger.info("\n" + "="*60)
    logger.info("AUSTRALIAN BUSHFIRE PREDICTION APP - USAGE INSTRUCTIONS")
    logger.info("="*60)
    
    logger.info("\n1. START THE APPLICATION:")
    logger.info("   python app.py")
    
    logger.info("\n2. TRAIN THE MODELS (Optional):")
    logger.info("   python train_models.py")
    
    logger.info("\n3. ACCESS THE WEB INTERFACE:")
    logger.info("   Open your browser and go to: http://localhost:5000")
    
    logger.info("\n4. API ENDPOINTS:")
    logger.info("   - GET  /api/health                    - Health check")
    logger.info("   - GET  /api/weather/<lat>/<lon>      - Get weather data")
    logger.info("   - GET  /api/fire-history/<lat>/<lon> - Get fire history")
    logger.info("   - POST /api/predict                  - Predict fire risk")
    
    logger.info("\n5. EXAMPLE API CALL:")
    logger.info("   curl -X POST http://localhost:5000/api/predict \\")
    logger.info("        -H 'Content-Type: application/json' \\")
    logger.info("        -d '{\"latitude\": -37.8136, \"longitude\": 144.9631, \"hours\": 72}'")
    
    logger.info("\n6. FEATURES:")
    logger.info("   - Real-time fire risk prediction")
    logger.info("   - Interactive web interface")
    logger.info("   - Machine learning models (Random Forest, XGBoost, LightGBM)")
    logger.info("   - Weather data integration")
    logger.info("   - Historical fire analysis")
    logger.info("   - Geographic risk assessment")

if __name__ == "__main__":
    print_usage_instructions()
    
    # Ask user if they want to test the API
    print("\n" + "="*50)
    response = input("Do you want to test the API endpoints? (y/n): ").lower().strip()
    
    if response == 'y':
        logger.info("Testing API endpoints...")
        logger.info("Make sure the app is running (python app.py) before testing!")
        input("Press Enter to continue...")
        test_api_endpoints()
        demo_prediction_scenarios()
    else:
        logger.info("Skipping API tests. Run this script again to test when the app is running.")
    
    logger.info("\nDemo completed!")
