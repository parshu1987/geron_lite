from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

app = Flask(__name__)

# IMPORTANT: Copy your custom transformer class from Jupyter notebook
# Column indices (adjust these if your data is different)
rooms_ix, bedrooms_ix, population_ix, households_ix = 3, 4, 5, 6

class CombinedAttributesAdder(BaseEstimator, TransformerMixin):
    """
    Custom transformer from Geron's book
    Copy this EXACTLY as it appears in your Jupyter notebook
    """
    def __init__(self, add_bedrooms_per_room=True):
        self.add_bedrooms_per_room = add_bedrooms_per_room
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        rooms_per_household = X[:, rooms_ix] / X[:, households_ix]
        population_per_household = X[:, population_ix] / X[:, households_ix]
        if self.add_bedrooms_per_room:
            bedrooms_per_room = X[:, bedrooms_ix] / X[:, rooms_ix]
            return np.c_[X, rooms_per_household, population_per_household, bedrooms_per_room]
        else:
            return np.c_[X, rooms_per_household, population_per_household]

# Load your trained model from Jupyter notebook
try:
    model = pickle.load(open('trained_model.pkl', 'rb'))
    pipeline = pickle.load(open('scaler.pkl', 'rb'))
    print("✅ Model and pipeline loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Model files not found!")
    print("Please run your Jupyter notebook first and save the model.")
    exit(1)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>California Housing Price Predictor</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            padding: 40px;
        }
        h1 {
            color: #667eea;
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 1.1em;
        }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        .form-group {
            display: flex;
            flex-direction: column;
        }
        label {
            color: #333;
            font-weight: 600;
            margin-bottom: 8px;
            font-size: 0.9em;
        }
        .hint {
            color: #999;
            font-size: 0.75em;
            margin-top: 3px;
        }
        input[type="number"], select {
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 1em;
            transition: border-color 0.3s;
        }
        input[type="number"]:focus, select:focus {
            outline: none;
            border-color: #667eea;
        }
        .btn-container {
            display: flex;
            gap: 15px;
            justify-content: center;
        }
        button {
            padding: 15px 40px;
            font-size: 1.1em;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s;
            font-weight: 600;
        }
        .predict-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        .reset-btn {
            background: #f0f0f0;
            color: #666;
        }
        .reset-btn:hover {
            background: #e0e0e0;
        }
        .result {
            margin-top: 30px;
            padding: 25px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 10px;
            text-align: center;
            display: none;
        }
        .result.show {
            display: block;
            animation: slideIn 0.5s ease;
        }
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(-10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        .result h2 {
            color: #667eea;
            margin-bottom: 10px;
            font-size: 1.5em;
        }
        .price {
            font-size: 3em;
            color: #764ba2;
            font-weight: bold;
        }
        .error {
            background: #ffe0e0;
            color: #c00;
        }
        .loading {
            display: none;
            text-align: center;
            margin-top: 20px;
        }
        .loading.show {
            display: block;
        }
        .info-box {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🏠 California Housing Price Predictor</h1>
        <p class="subtitle">Based on Aurélien Géron's Machine Learning Model</p>
        
        <div class="info-box">
            <strong>📊 Model Info:</strong> This uses your trained model from the Jupyter notebook
        </div>
        
        <form id="predictionForm">
            <div class="form-grid">
                <div class="form-group">
                    <label for="longitude">Longitude
                        <span class="hint">(-124.35 to -114.31)</span>
                    </label>
                    <input type="number" id="longitude" step="0.01" required value="-122.23">
                </div>
                
                <div class="form-group">
                    <label for="latitude">Latitude
                        <span class="hint">(32.54 to 41.95)</span>
                    </label>
                    <input type="number" id="latitude" step="0.01" required value="37.88">
                </div>
                
                <div class="form-group">
                    <label for="housing_median_age">Housing Median Age
                        <span class="hint">(years)</span>
                    </label>
                    <input type="number" id="housing_median_age" step="1" required value="41">
                </div>
                
                <div class="form-group">
                    <label for="total_rooms">Total Rooms
                        <span class="hint">(count)</span>
                    </label>
                    <input type="number" id="total_rooms" step="1" required value="880">
                </div>
                
                <div class="form-group">
                    <label for="total_bedrooms">Total Bedrooms
                        <span class="hint">(count)</span>
                    </label>
                    <input type="number" id="total_bedrooms" step="1" required value="129">
                </div>
                
                <div class="form-group">
                    <label for="population">Population
                        <span class="hint">(count)</span>
                    </label>
                    <input type="number" id="population" step="1" required value="322">
                </div>
                
                <div class="form-group">
                    <label for="households">Households
                        <span class="hint">(count)</span>
                    </label>
                    <input type="number" id="households" step="1" required value="126">
                </div>
                
                <div class="form-group">
                    <label for="median_income">Median Income
                        <span class="hint">(in $10,000s)</span>
                    </label>
                    <input type="number" id="median_income" step="0.0001" required value="8.3252">
                </div>
                
                <div class="form-group">
                    <label for="ocean_proximity">Ocean Proximity</label>
                    <select id="ocean_proximity" required>
                        <option value="<1H OCEAN">< 1H Ocean</option>
                        <option value="INLAND">Inland</option>
                        <option value="NEAR OCEAN">Near Ocean</option>
                        <option value="NEAR BAY" selected>Near Bay</option>
                        <option value="ISLAND">Island</option>
                    </select>
                </div>
            </div>
            
            <div class="btn-container">
                <button type="submit" class="predict-btn">Predict Price</button>
                <button type="button" class="reset-btn" onclick="resetForm()">Reset</button>
            </div>
        </form>
        
        <div class="loading" id="loading">
            <p>🔄 Making prediction...</p>
        </div>
        
        <div class="result" id="result"></div>
    </div>
    
    <script>
        document.getElementById('predictionForm').onsubmit = async (e) => {
            e.preventDefault();
            
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            
            loading.classList.add('show');
            result.classList.remove('show');
            
            const formData = {
                longitude: parseFloat(document.getElementById('longitude').value),
                latitude: parseFloat(document.getElementById('latitude').value),
                housing_median_age: parseFloat(document.getElementById('housing_median_age').value),
                total_rooms: parseFloat(document.getElementById('total_rooms').value),
                total_bedrooms: parseFloat(document.getElementById('total_bedrooms').value),
                population: parseFloat(document.getElementById('population').value),
                households: parseFloat(document.getElementById('households').value),
                median_income: parseFloat(document.getElementById('median_income').value),
                ocean_proximity: document.getElementById('ocean_proximity').value
            };
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(formData)
                });
                
                const data = await response.json();
                loading.classList.remove('show');
                
                if (data.status === 'success') {
                    result.className = 'result show';
                    result.innerHTML = `
                        <h2>Predicted Median House Value</h2>
                        <div class="price">$${data.prediction.toLocaleString()}</div>
                        <p style="margin-top: 10px; color: #666;">
                            Based on your trained model from the notebook
                        </p>
                    `;
                } else {
                    result.className = 'result show error';
                    result.innerHTML = `<h2>Error</h2><p>${data.error}</p>`;
                }
            } catch (error) {
                loading.classList.remove('show');
                result.className = 'result show error';
                result.innerHTML = `<h2>Error</h2><p>Failed to get prediction: ${error}</p>`;
            }
        };
        
        function resetForm() {
            document.getElementById('predictionForm').reset();
            document.getElementById('result').classList.remove('show');
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Create DataFrame with the exact format your model expects
        input_data = pd.DataFrame([{
            'longitude': data['longitude'],
            'latitude': data['latitude'],
            'housing_median_age': data['housing_median_age'],
            'total_rooms': data['total_rooms'],
            'total_bedrooms': data['total_bedrooms'],
            'population': data['population'],
            'households': data['households'],
            'median_income': data['median_income'],
            'ocean_proximity': data['ocean_proximity']
        }])
        
        # If you used a pipeline (like in Geron's book), use it directly
        try:
            prediction = model.predict(input_data)[0]
        except:
            # If pipeline is separate, apply it first
            processed_data = pipeline.transform(input_data)
            prediction = model.predict(processed_data)[0]
        
        # Convert to dollars (the target is in $100,000s)
        prediction_dollars = prediction * 1
        
        return jsonify({
            'prediction': round(prediction_dollars, 2),
            'status': 'success'
        })
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        })

if __name__ == '__main__':
    print("=" * 60)
    print("🏠 California Housing Price Predictor")
    print("=" * 60)
    print("✅ Model loaded from your Jupyter notebook")
    print("Server starting at http://localhost:5000")
    print("Press CTRL+C to stop the server")
    print("=" * 60)
    app.run(debug=True, port=5000)