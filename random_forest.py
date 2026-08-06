import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, 
    r2_score, 
    mean_absolute_error, 
    accuracy_score, 
    classification_report, 
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("Crop_recommendation.csv")

# Encode the crop labels (for classification)
label_encoder = LabelEncoder()
data['label'] = label_encoder.fit_transform(data['label'])  # Convert crop types to numeric

# Features and Targets
X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'soil_moisture', 'soil_type']]
y = data[['water_usage_efficiency', 'label']]  # Combine targets into one DataFrame

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Separate targets for training and testing
y_water_train = y_train['water_usage_efficiency']
y_crop_train = y_train['label']
y_water_test = y_test['water_usage_efficiency']
y_crop_test = y_test['label']

# Train Random Forest for water prediction (regression)
rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
rf_regressor.fit(X_train, y_water_train)

# Train Random Forest for crop type prediction (classification)
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_crop_train)

# Predictions
water_pred = rf_regressor.predict(X_test)
crop_pred = rf_classifier.predict(X_test)

# Evaluate the models
print("\nModel Evaluation:")

# Regression model evaluation
print("\nRegression Model (Water Prediction):")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_water_test, water_pred):.2f}")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_water_test, water_pred)):.2f}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_water_test, water_pred):.2f}")
print(f"R-Squared (R²): {r2_score(y_water_test, water_pred):.2f}")

# Classification model evaluation
print("\nClassification Model (Crop Prediction):")
print(f"Accuracy: {accuracy_score(y_crop_test, crop_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_crop_test, crop_pred, target_names=label_encoder.classes_))
print("\nConfusion Matrix:")
print(confusion_matrix(y_crop_test, crop_pred))

# Predict for new inputs
def predict_water_and_crop(input_data):
    """
    Predicts the amount of water and the crop type for a given input.
    """
    if len(input_data) != len(X.columns):
        return f"Invalid input length. Expected {len(X.columns)} features."
    
    try:
        # Ensure input data has a precision of up to 3 decimal places
        input_data = [round(float(val), 3) for val in input_data]
        
        # Predict water usage
        water_needed = rf_regressor.predict([input_data])[0]
        water_needed = round(water_needed, 3)  # Round to 3 decimal places
        
        # Predict crop type
        crop_label = rf_classifier.predict([input_data])[0]
        crop_name = label_encoder.inverse_transform([int(crop_label)])[0]
        
        return water_needed, crop_name
    except Exception as e:
        return f"Error in prediction: {str(e)}"

# Example input (Replace with real values as per dataset)
example_input = [85, 58, 41, 21.77, 80.31, 7.03, 226.65, 12.85, 3]  # Adjust as needed

# Predict and display results
predicted_water, predicted_crop = predict_water_and_crop(example_input)
print("\nPrediction for Input Data:")
print(f"Amount of Water Needed: {predicted_water:.3f}")
print(f"Crop Type: {predicted_crop}")

# Feature Importance Plot (Optional)
feature_importances = rf_regressor.feature_importances_
plt.barh(X.columns, feature_importances)
plt.title("Feature Importance for Water Prediction")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()
