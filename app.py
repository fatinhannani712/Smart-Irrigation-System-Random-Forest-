from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load the dataset
data = pd.read_csv("Crop_recommendation.csv")

# Encode the crop labels (for classification)
label_encoder = LabelEncoder()
data['label'] = label_encoder.fit_transform(data['label'])  # Convert crop types to numeric

# Features and Targets
X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'soil_moisture', 'soil_type']]
y = data[['water_usage_efficiency', 'label']]  # Combine targets into one DataFrame

# Train Random Forest for water prediction (regression)
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
rf_regressor.fit(X, y['water_usage_efficiency'])

# Train Random Forest for crop type prediction (classification)
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X, y['label'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        # Extract user input from the form
        temperature = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        ph = float(request.form['Ph'])
        rainfall = float(request.form['Rainfall'])
        soil_moisture = float(request.form['SoilMoisture'])
        soil_type = int(request.form['SoilType'])  # assuming soil type is an integer

        # Prepare the input data for prediction
        input_data = [N, P, K, temperature, humidity, ph, rainfall, soil_moisture, soil_type]

        # Predict water usage and crop
        water_needed = rf_regressor.predict([input_data])[0]
        crop_label = rf_classifier.predict([input_data])[0]
        crop_name = label_encoder.inverse_transform([int(crop_label)])[0]

        # Return the result to the template
        return render_template('index.html', predicted_water=round(water_needed, 3), predicted_crop=crop_name)

    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)
