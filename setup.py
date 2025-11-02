#!/usr/bin/env python3
"""
Setup script for the Australian Bushfire Prediction App.

This script helps set up the environment and install dependencies.
"""

import os
import sys
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        logger.error("Python 3.8 or higher is required")
        sys.exit(1)
    logger.info(f"✓ Python {sys.version.split()[0]} detected")

def install_dependencies():
    """Install required dependencies."""
    logger.info("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        logger.info("✓ Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Failed to install dependencies: {e}")
        sys.exit(1)

def create_directories():
    """Create necessary directories."""
    directories = [
        "models",
        "data",
        "logs",
        "static/css",
        "static/js",
        "templates"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"✓ Created directory: {directory}")

def create_env_file():
    """Create environment file from example."""
    if not os.path.exists(".env"):
        if os.path.exists("env_example.txt"):
            with open("env_example.txt", "r") as src:
                with open(".env", "w") as dst:
                    dst.write(src.read())
            logger.info("✓ Created .env file from template")
        else:
            logger.warning("No env_example.txt found, skipping .env creation")
    else:
        logger.info("✓ .env file already exists")

def run_tests():
    """Run basic tests to verify setup."""
    logger.info("Running basic tests...")
    
    try:
        # Test imports
        from src.utils.config import Config
        from src.data_collector import DataCollector
        from src.models.fire_predictor import FirePredictor
        
        logger.info("✓ All modules imported successfully")
        
        # Test configuration
        config = Config()
        logger.info("✓ Configuration loaded successfully")
        
        # Test data collector
        collector = DataCollector()
        logger.info("✓ Data collector initialized successfully")
        
        # Test predictor
        predictor = FirePredictor()
        logger.info("✓ Fire predictor initialized successfully")
        
    except Exception as e:
        logger.error(f"✗ Test failed: {e}")
        return False
    
    return True

def print_next_steps():
    """Print instructions for next steps."""
    logger.info("\n" + "="*60)
    logger.info("SETUP COMPLETED SUCCESSFULLY!")
    logger.info("="*60)
    
    logger.info("\nNext steps:")
    logger.info("1. Train the models: python train_models.py")
    logger.info("2. Start the application: python app.py")
    logger.info("3. Open your browser: http://localhost:5000")
    logger.info("4. Run the demo: python demo.py")
    
    logger.info("\nOptional:")
    logger.info("- Edit .env file to configure API keys and settings")
    logger.info("- Add real data sources to replace mock data")
    logger.info("- Customize the web interface in templates/ and static/")
    
    logger.info("\nFor more information, see README.md")

def main():
    """Main setup function."""
    logger.info("Setting up Australian Bushfire Prediction App...")
    
    # Check Python version
    check_python_version()
    
    # Create directories
    create_directories()
    
    # Install dependencies
    install_dependencies()
    
    # Create environment file
    create_env_file()
    
    # Run tests
    if run_tests():
        print_next_steps()
    else:
        logger.error("Setup completed with errors. Please check the logs above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
