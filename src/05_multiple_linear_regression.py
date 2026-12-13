from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "Real estate valuation data set.xlsx"
)

FIGURES_DIR = PROJECT_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_excel(DATA_PATH, sheet_name=0)

df.columns = [
    "record_id",
    "transaction_date",
    "house_age",
    "distance_to_mrt",
    "convenience_stores",
    "latitude",
    "longitude",
    "price_per_unit_area"
]

features = [
    "transaction_date",
    "house_age",
    "distance_to_mrt",
    "convenience_stores",
    "latitude",
    "longitude"
]

X = df[features].to_numpy()

y = df["price_per_unit_area"].to_numpy()


# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
# ==========================================
# 4. FEATURE STANDARDIZATION
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeature Standardization")

print("Means:", X_train_scaled.mean(axis=0))

print("Standard deviations:",
      X_train_scaled.std(axis=0))

print("\nFirst standardized training example:")

print(X_train_scaled[0])
# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def compute_model_output(X, w, b):

    predictions = X @ w + b

    return predictions
# ==========================================
# 6. COST FUNCTION
# ==========================================

def compute_cost(X, y, w, b):

    predictions = compute_model_output(X, w, b)

    errors = predictions - y

    cost = np.mean(errors ** 2) / 2

    return cost
# ==========================================
# 7. COMPUTE GRADIENTS
# ==========================================

def compute_gradient(X, y, w, b):

    m = len(y)

    predictions = compute_model_output(X, w, b)

    errors = predictions - y

    dj_dw = (X.T @ errors) / m

    dj_db = np.mean(errors)

    return dj_dw, dj_db
# ==========================================
# 8. GRADIENT DESCENT
# ==========================================

def gradient_descent(X, y, w, b, alpha, num_iters):

    w = w.copy()

    J_history = [compute_cost(X, y, w, b)]

    for i in range(num_iters):

        dj_dw, dj_db = compute_gradient(X, y, w, b)

        w = w - alpha * dj_dw

        b = b - alpha * dj_db

        cost = compute_cost(X, y, w, b)

        J_history.append(cost)

        if (i + 1) % 200 == 0:

            print(
                f"Iteration {i + 1:4d} | "
                f"Cost: {cost:.6f}"
            )

    return w, b, J_history


# ==========================================
# 9. TRAIN MULTIPLE LINEAR REGRESSION
# ==========================================

w_initial = np.zeros(X_train_scaled.shape[1])

b_initial = float(y_train.mean())

alpha = 0.1

num_iters = 2000

print("\nInitial weights:", w_initial)

print("\nStarting Multiple Linear Regression Training")

w_trained, b_trained, J_history = gradient_descent(
    X_train_scaled,
    y_train,
    w_initial,
    b_initial,
    alpha,
    num_iters
)

print("\nFinal Training Results")

print("Initial cost:", J_history[0])

print("Final cost:", J_history[-1])

print("Trained bias:", b_trained)

print("\nLearned weights:")

for feature, weight in zip(features, w_trained):

    print(f"{feature:20s}: {weight:.6f}")
    # ==========================================
# 10. EVALUATION METRICS
# ==========================================

def evaluate_model(y_actual, y_predicted):

    errors = y_actual - y_predicted

    mae = np.mean(np.abs(errors))

    mse = np.mean(errors ** 2)

    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)

    ss_tot = np.sum(
        (y_actual - np.mean(y_actual)) ** 2
    )

    r2 = 1 - ss_res / ss_tot

    return mae, mse, rmse, r2


# ==========================================
# 11. EVALUATE CUSTOM MODEL
# ==========================================

train_predictions = compute_model_output(
    X_train_scaled, w_trained, b_trained
)

test_predictions = compute_model_output(
    X_test_scaled, w_trained, b_trained
)

train_metrics = evaluate_model(
    y_train, train_predictions
)

test_metrics = evaluate_model(
    y_test, test_predictions
)


# ==========================================
# 12. SCIKIT-LEARN COMPARISON
# ==========================================

sklearn_model = LinearRegression()

sklearn_model.fit(X_train_scaled, y_train)

sklearn_predictions = sklearn_model.predict(
    X_test_scaled
)

sklearn_metrics = evaluate_model(
    y_test, sklearn_predictions
)

results = pd.DataFrame(
    [
        train_metrics,
        test_metrics,
        sklearn_metrics
    ],
    columns=["MAE", "MSE", "RMSE", "R2"],
    index=[
        "Custom Model - Train",
        "Custom Model - Test",
        "Scikit-learn - Test"
    ]
)

print("\nModel Evaluation Results")

print(results.round(4))

results.to_csv(
    PROJECT_DIR
    / "reports"
    / "multiple_regression_metrics.csv"
)

print("\nMaximum prediction difference:",
      np.max(np.abs(
          test_predictions - sklearn_predictions
      )))
# ==========================================
# 13. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(J_history)

plt.title("Multiple Linear Regression - Training Cost")
plt.xlabel("Iteration")
plt.ylabel("Cost")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "08_multiple_regression_loss.png",
    dpi=200
)

plt.close()


# ==========================================
# 14. ACTUAL VS PREDICTED
# ==========================================

plt.figure(figsize=(8, 7))

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.7
)

minimum = min(y_test.min(), test_predictions.min())

maximum = max(y_test.max(), test_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    color="red",
    label="Perfect Prediction"
)

plt.title("Multiple Linear Regression - Test Predictions")

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "09_multiple_actual_vs_predicted.png",
    dpi=200
)

plt.close()


# ==========================================
# 15. RESIDUAL ANALYSIS
# ==========================================

residuals = y_test - test_predictions

plt.figure(figsize=(9, 5))

plt.scatter(test_predictions, residuals, alpha=0.7)

plt.axhline(0, color="red", linestyle="--")

plt.title("Multiple Linear Regression - Residual Analysis")

plt.xlabel("Predicted Price")
plt.ylabel("Actual - Predicted")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "10_multiple_residuals.png",
    dpi=200
)

plt.close()

print("\nMultiple Linear Regression completed!")
print("Results saved in reports/")

# ==========================================
# 16. SAVE THE TRAINED MODEL
# ==========================================

MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_data = {
    "model_type": "Multiple Linear Regression",

    "features": features,

    "weights": w_trained.tolist(),

    "bias": float(b_trained),

    "feature_means": scaler.mean_.tolist(),

    "feature_scales": scaler.scale_.tolist(),

    "learning_rate": alpha,

    "iterations": num_iters,

    "test_metrics": {
        "MAE": float(test_metrics[0]),
        "MSE": float(test_metrics[1]),
        "RMSE": float(test_metrics[2]),
        "R2": float(test_metrics[3])
    }
}

MODEL_PATH = MODEL_DIR / "linear_regression.json"

with open(MODEL_PATH, "w", encoding="utf-8") as file:

    json.dump(model_data, file, indent=4)

print("\nModel saved successfully!")
print("Model location:", MODEL_PATH)

# ==========================================
# 17. FINAL MODEL COMPARISON
# ==========================================

simple_results = pd.read_csv(
    PROJECT_DIR
    / "reports"
    / "simple_regression_metrics.csv"
)

simple_test = simple_results[
    simple_results["Dataset"] == "Testing"
].iloc[0]

# Mean-price baseline
baseline_predictions = np.full(
    y_test.shape,
    y_train.mean()
)

baseline_metrics = evaluate_model(
    y_test,
    baseline_predictions
)

comparison = pd.DataFrame(
    [
        baseline_metrics,

        [
            simple_test["MAE"],
            simple_test["MSE"],
            simple_test["RMSE"],
            simple_test["R2"]
        ],

        test_metrics,

        sklearn_metrics
    ],

    columns=["MAE", "MSE", "RMSE", "R2"],

    index=[
        "Mean Baseline",
        "Simple Regression",
        "Multiple Regression",
        "Scikit-learn"
    ]
)

print("\nFinal Model Comparison")

print(comparison.round(4).to_string())

comparison.to_csv(
    PROJECT_DIR
    / "reports"
    / "final_model_comparison.csv"
)


# Compare prediction errors
comparison[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

plt.title("Real Estate Prediction - Model Comparison")

plt.ylabel("Prediction Error")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "11_final_model_comparison.png",
    dpi=200
)

plt.close()

print("\nFinal comparison saved successfully!")
