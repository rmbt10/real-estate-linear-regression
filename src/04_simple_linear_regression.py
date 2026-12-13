
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "Real estate valuation data set.xlsx"
)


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


# ==========================================
# 3. SELECT ONE FEATURE AND TARGET
# ==========================================

X = df["distance_to_mrt"].to_numpy()

y = df["price_per_unit_area"].to_numpy()


# ==========================================
# 4. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 5. INSPECT OUR VARIABLES
# ==========================================

print("Simple Linear Regression")

print("\nFeature:", "distance_to_mrt")
print("Target:", "price_per_unit_area")

print("\nDataset shapes:")
print("X:", X.shape)
print("y:", y.shape)

print("\nTraining shapes:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting shapes:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nCorrelation:")
print(df["distance_to_mrt"].corr(
    df["price_per_unit_area"]
))

# ==========================================
# 6. SIMPLE LINEAR REGRESSION FUNCTION
# ==========================================

def compute_model_output(x, w, b):

    prediction = w * x + b

    return prediction


# ==========================================
# 7. INITIAL MODEL PARAMETERS
# ==========================================

w = -0.005
b = 60

y_train_predicted = compute_model_output(
    X_train,
    w,
    b
)

print("\nFirst 5 Predictions")

for i in range(5):

    print(
        f"Distance: {X_train[i]:.2f} | "
        f"Actual Price: {y_train[i]:.2f} | "
        f"Predicted Price: {y_train_predicted[i]:.2f}"
    )


# ==========================================
# 8. VISUALIZE OUR FIRST MODEL
# ==========================================

x_line = np.linspace(
    X_train.min(),
    X_train.max(),
    100
)

y_line = compute_model_output(
    x_line,
    w,
    b
)

plt.figure(figsize=(9, 6))

plt.scatter(
    X_train,
    y_train,
    alpha=0.6,
    label="Training Data"
)

plt.plot(
    x_line,
    y_line,
    color="red",
    label="Initial Prediction Line"
)

plt.title("Simple Linear Regression - Initial Model")
plt.xlabel("Distance to MRT (meters)")
plt.ylabel("Price per Unit Area")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ==========================================
# 7. COMPUTE COST FUNCTION
# ==========================================

def compute_cost(x, y, w, b):

    m = len(x)

    total_cost = 0

    for i in range(m):

        prediction = w * x[i] + b

        error = prediction - y[i]

        cost = error ** 2

        total_cost += cost

    total_cost = total_cost / (2 * m)

    return total_cost

# ==========================================
# 8. INITIAL MODEL COST
# ==========================================

initial_cost = compute_cost(
    X_train,
    y_train,
    w,
    b
)

print("\nInitial Model Evaluation")

print("Weight:", w)
print("Bias:", b)

print("Initial Cost:", initial_cost)

# ==========================================
# 9. COMPUTE GRADIENTS
# ==========================================

def compute_gradient(x, y, w, b):

    m = len(x)

    dj_dw = 0
    dj_db = 0

    for i in range(m):

        prediction = w * x[i] + b

        error = prediction - y[i]

        dj_dw += error * x[i]

        dj_db += error

    dj_dw = dj_dw / m

    dj_db = dj_db / m

    return dj_dw, dj_db

# ==========================================
# 10. FIRST GRADIENT DESCENT UPDATE
# ==========================================

x_train_km = X_train / 1000.0

w_gd = 0.0
b_gd = float(y_train.mean())

alpha = 0.1

cost_before = compute_cost(
    x_train_km,
    y_train,
    w_gd,
    b_gd
)

dj_dw, dj_db = compute_gradient(
    x_train_km,
    y_train,
    w_gd,
    b_gd
)

w_new = w_gd - alpha * dj_dw
b_new = b_gd - alpha * dj_db

cost_after = compute_cost(
    x_train_km,
    y_train,
    w_new,
    b_new
)

print("\nFirst Gradient Descent Update")
print("--------------------------------")

print("Weight gradient:", dj_dw)
print("Bias gradient:", dj_db)

print("Updated weight:", w_new)
print("Updated bias:", b_new)

print("Cost before update:", cost_before)
print("Cost after update:", cost_after)


# ==========================================
# 11. GRADIENT DESCENT FUNCTION
# ==========================================

def gradient_descent(x, y, w_in, b_in, alpha, num_iters):

    w = w_in
    b = b_in

    J_history = []

    # Store the initial cost
    J_history.append(compute_cost(x, y, w, b))

    for i in range(num_iters):

        # Calculate gradients
        dj_dw, dj_db = compute_gradient(x, y, w, b)

        # Update model parameters
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        # Calculate the new cost
        cost = compute_cost(x, y, w, b)

        J_history.append(cost)

        # Display progress every 100 iterations
        if (i + 1) % 100 == 0:
            print(
                f"Iteration {i + 1:4d} | "
                f"Cost: {cost:.6f} | "
                f"w: {w:.6f} | "
                f"b: {b:.6f}"
            )

    return w, b, J_history

# ==========================================
# 12. TRAIN THE MODEL
# ==========================================

w_initial = 0.0
b_initial = float(y_train.mean())

alpha = 0.1
num_iters = 1000

print("\nStarting Gradient Descent Training")
print("-----------------------------------")

w_trained, b_trained, J_history = gradient_descent(
    x_train_km,
    y_train,
    w_initial,
    b_initial,
    alpha,
    num_iters
)

print("\nFinal Training Results")
print("----------------------")

print("Iterations:", num_iters)
print("Learning rate:", alpha)

print("Trained weight:", w_trained)
print("Trained bias:", b_trained)

print("Initial cost:", J_history[0])
print("Final cost:", J_history[-1])

cost_reduction = (
    (J_history[0] - J_history[-1])
    / J_history[0]
) * 100

print(f"Cost reduction: {cost_reduction:.2f}%")

# ==========================================
# 13. VISUALIZE TRAINING LOSS
# ==========================================

FIGURES_DIR = PROJECT_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(9, 5))

plt.plot(
    range(len(J_history)),
    J_history,
    label="Training Cost"
)

plt.title("Gradient Descent - Training Loss")
plt.xlabel("Iteration")
plt.ylabel("Cost J(w, b)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "05_simple_regression_loss.png",
    dpi=200
)

plt.close()

# ==========================================
# 14. COMPARE INITIAL AND TRAINED MODELS
# ==========================================

x_line_km = np.linspace(
    x_train_km.min(),
    x_train_km.max(),
    100
)

# Original manually selected model
# Convert km back to meters for the original model
y_initial_line = compute_model_output(
    x_line_km * 1000,
    w,
    b
)

# Trained model using kilometers
y_trained_line = compute_model_output(
    x_line_km,
    w_trained,
    b_trained
)

plt.figure(figsize=(10, 6))

plt.scatter(
    x_train_km,
    y_train,
    alpha=0.5,
    label="Training Data"
)

plt.plot(
    x_line_km,
    y_initial_line,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Initial Model"
)

plt.plot(
    x_line_km,
    y_trained_line,
    color="green",
    linewidth=2,
    label="Trained Model"
)

plt.title("Simple Linear Regression - Before and After Training")
plt.xlabel("Distance to MRT (km)")
plt.ylabel("Price per Unit Area")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "06_simple_regression_comparison.png",
    dpi=200
)

plt.show()
plt.close()

# ==========================================
# 15. REGRESSION EVALUATION METRICS
# ==========================================

def evaluate_model(y_actual, y_predicted):

    errors = y_actual - y_predicted

    # Mean Absolute Error
    mae = np.mean(np.abs(errors))

    # Mean Squared Error
    mse = np.mean(errors ** 2)

    # Root Mean Squared Error
    rmse = np.sqrt(mse)

    # R-squared
    ss_res = np.sum(errors ** 2)

    ss_tot = np.sum(
        (y_actual - np.mean(y_actual)) ** 2
    )

    r2 = 1 - (ss_res / ss_tot)

    return mae, mse, rmse, r2

# ==========================================
# 16. TRAINING AND TESTING EVALUATION
# ==========================================

# Convert testing distances to kilometers
x_test_km = X_test / 1000.0

# Generate predictions
train_predictions = compute_model_output(
    x_train_km,
    w_trained,
    b_trained
)

test_predictions = compute_model_output(
    x_test_km,
    w_trained,
    b_trained
)

# Evaluate training predictions
train_mae, train_mse, train_rmse, train_r2 = evaluate_model(
    y_train,
    train_predictions
)

# Evaluate testing predictions
test_mae, test_mse, test_rmse, test_r2 = evaluate_model(
    y_test,
    test_predictions
)

print("\nTraining Performance")
print("-------------------------")

print(f"MAE:  {train_mae:.4f}")
print(f"MSE:  {train_mse:.4f}")
print(f"RMSE: {train_rmse:.4f}")
print(f"R2:   {train_r2:.4f}")

print("\nTesting Performance")
print("-------------------------")

print(f"MAE:  {test_mae:.4f}")
print(f"MSE:  {test_mse:.4f}")
print(f"RMSE: {test_rmse:.4f}")
print(f"R2:   {test_r2:.4f}")

# ==========================================
# 17. ACTUAL VS PREDICTED PRICES
# ==========================================

plt.figure(figsize=(8, 7))

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.7,
    label="Test Predictions"
)

min_value = min(
    y_test.min(),
    test_predictions.min()
)

max_value = max(
    y_test.max(),
    test_predictions.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.title("Simple Linear Regression - Test Predictions")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "07_simple_actual_vs_predicted.png",
    dpi=200
)

plt.close()

# ==========================================
# 18. SAVE EVALUATION RESULTS
# ==========================================

results = pd.DataFrame({
    "Dataset": ["Training", "Testing"],
    "MAE": [train_mae, test_mae],
    "MSE": [train_mse, test_mse],
    "RMSE": [train_rmse, test_rmse],
    "R2": [train_r2, test_r2]
})

results.to_csv(
    PROJECT_DIR / "reports" / "simple_regression_metrics.csv",
    index=False
)

print("\nEvaluation completed successfully!")
print("Metrics and figures saved in reports/")
