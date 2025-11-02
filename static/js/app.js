// JavaScript for Australian Bushfire Prediction App

document.addEventListener('DOMContentLoaded', function() {
    const predictionForm = document.getElementById('predictionForm');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const predictionResults = document.getElementById('predictionResults');
    const errorMessage = document.getElementById('errorMessage');
    const resultsContent = document.getElementById('resultsContent');
    const errorText = document.getElementById('errorText');

    // Form submission handler
    predictionForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const latitude = parseFloat(document.getElementById('latitude').value);
        const longitude = parseFloat(document.getElementById('longitude').value);
        const predictionHours = parseInt(document.getElementById('predictionHours').value);
        
        // Validate inputs
        if (isNaN(latitude) || isNaN(longitude)) {
            showError('Please enter valid latitude and longitude values.');
            return;
        }
        
        if (latitude < -43.6 || latitude > -10.7 || longitude < 113.3 || longitude > 153.6) {
            showError('Please enter coordinates within Australia.');
            return;
        }
        
        // Show loading spinner
        showLoading();
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    latitude: latitude,
                    longitude: longitude,
                    hours: predictionHours
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                showResults(data.prediction);
            } else {
                showError(data.error || 'An error occurred while making the prediction.');
            }
        } catch (error) {
            showError('Network error: ' + error.message);
        }
    });
    
    function showLoading() {
        hideAll();
        loadingSpinner.style.display = 'block';
    }
    
    function showResults(prediction) {
        hideAll();
        
        const riskLevel = prediction.risk_level.toLowerCase().replace(' ', '-');
        const riskScore = prediction.fire_risk_score;
        const confidence = Math.round(prediction.confidence * 100);
        
        resultsContent.innerHTML = `
            <div class="prediction-card p-4 mb-3">
                <div class="row">
                    <div class="col-md-6">
                        <h4>Fire Risk Assessment</h4>
                        <p class="mb-2"><strong>Risk Score:</strong> ${riskScore}/10</p>
                        <p class="mb-2"><strong>Risk Level:</strong> 
                            <span class="risk-level risk-${riskLevel}">${prediction.risk_level}</span>
                        </p>
                        <p class="mb-2"><strong>Confidence:</strong> ${confidence}%</p>
                        <p class="mb-0"><strong>Prediction Horizon:</strong> ${prediction.prediction_hours} hours</p>
                    </div>
                    <div class="col-md-6">
                        <h5>Location</h5>
                        <p class="mb-1"><strong>Latitude:</strong> ${prediction.location.latitude}</p>
                        <p class="mb-1"><strong>Longitude:</strong> ${prediction.location.longitude}</p>
                        <p class="mb-0"><strong>Timestamp:</strong> ${new Date(prediction.timestamp).toLocaleString()}</p>
                    </div>
                </div>
            </div>
            
            ${prediction.note ? `<div class="alert alert-warning"><i class="fas fa-info-circle"></i> ${prediction.note}</div>` : ''}
            
            <div class="weather-info">
                <h5><i class="fas fa-cloud-sun weather-icon"></i>Weather Conditions</h5>
                <p class="mb-1">Current weather data has been analyzed to generate this prediction.</p>
                <p class="mb-0">The model considers temperature, humidity, wind speed, rainfall, and other meteorological factors.</p>
            </div>
            
            <div class="mt-3">
                <h6>Individual Model Predictions:</h6>
                <div class="row">
                    ${Object.entries(prediction.individual_predictions).map(([model, score]) => `
                        <div class="col-md-3 mb-2">
                            <div class="card">
                                <div class="card-body p-2 text-center">
                                    <small class="text-muted">${model.replace('_', ' ').toUpperCase()}</small>
                                    <div class="fw-bold">${score.toFixed(2)}</div>
                                </div>
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
        
        predictionResults.style.display = 'block';
    }
    
    function showError(message) {
        hideAll();
        errorText.textContent = message;
        errorMessage.style.display = 'block';
    }
    
    function hideAll() {
        loadingSpinner.style.display = 'none';
        predictionResults.style.display = 'none';
        errorMessage.style.display = 'none';
    }
});

// Utility functions
function scrollToPrediction() {
    document.getElementById('prediction').scrollIntoView({
        behavior: 'smooth'
    });
}

function setLocation(lat, lon) {
    document.getElementById('latitude').value = lat;
    document.getElementById('longitude').value = lon;
    
    // Scroll to prediction form
    scrollToPrediction();
}

// Add smooth scrolling for navigation links
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth'
            });
        }
    });
});

// Add some interactive features
document.addEventListener('DOMContentLoaded', function() {
    // Add hover effects to cards
    const cards = document.querySelectorAll('.card');
    cards.forEach(card => {
        card.addEventListener('mouseenter', function() {
            this.style.transform = 'translateY(-5px)';
            this.style.transition = 'transform 0.3s ease';
        });
        
        card.addEventListener('mouseleave', function() {
            this.style.transform = 'translateY(0)';
        });
    });
    
    // Add click animation to buttons
    const buttons = document.querySelectorAll('.btn');
    buttons.forEach(button => {
        button.addEventListener('click', function() {
            this.style.transform = 'scale(0.95)';
            setTimeout(() => {
                this.style.transform = 'scale(1)';
            }, 150);
        });
    });
});
