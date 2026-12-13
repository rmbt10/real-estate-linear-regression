
from pathlib import Path
import json
import numpy as np


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "linear_regression.json"
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

with open(MODEL_PATH, "r", encoding="utf-8") as file:

    model = json.load(file)

features = model["features"]

weights = np.array(model["weights"])

bias = model["bias"]

means = np.array(model["feature_means"])

scales = np.array(model["feature_scales"])


# ==========================================
# 3. PREDICTION FUNCTION
# ==========================================

def predict_price(property_data):

    # Arrange features in the correct order
    X = np.array([
        property_data[feature]
        for feature in features
    ], dtype=float)

    # Apply the training standardization
    X_scaled = (X - means) / scales

    # Calculate the predicted price
    prediction = X_scaled @ weights + bias

    return float(prediction)


# ==========================================
# 4. NEW PROPERTY EXAMPLE
# ==========================================

new_property = {
    "transaction_date": 2013.5,
    "house_age": 15,
    "distance_to_mrt": 800,
    "convenience_stores": 5,
    "latitude": 24.98,
    "longitude": 121.54
}


# ==========================================
# 5. GENERATE PREDICTION
# ==========================================

predicted_price = predict_price(new_property)

print("Real Estate Price Prediction")
print("-----------------------------")

for feature, value in new_property.items():

    print(f"{feature:22s}: {value}")

print("\nPrediction Result")

print(
    f"Predicted price per unit area: "
    f"{predicted_price:.4f}"
)

print(
    f"Estimated TWD per Ping: "
    f"{predicted_price * 10000:,.2f}"
)

print("\nEducational estimate, not a market valuation.")
