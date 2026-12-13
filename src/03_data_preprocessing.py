
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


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
# 3. DATA QUALITY CHECKS
# ==========================================

print("Missing Values:")
print(df.isnull().sum())

print("\nDuplicate Observations:")

features = [
    "transaction_date",
    "house_age",
    "distance_to_mrt",
    "convenience_stores",
    "latitude",
    "longitude"
]

target = "price_per_unit_area"

duplicate_count = df.duplicated(
    subset=features + [target]
).sum()

print("Duplicate rows:", duplicate_count)


# ==========================================
# 4. SELECT FEATURES AND TARGET
# ==========================================

X = df[features].copy()

y = df[target].copy()

print("\nOriginal Dataset:")
print("X shape:", X.shape)
print("y shape:", y.shape)


# ==========================================
# 5. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\nDataset Splitting Results")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nPreprocessing completed successfully!")
