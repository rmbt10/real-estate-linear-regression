
from pathlib import Path
import pandas as pd

# 1. Locate the dataset
project_dir = Path(__file__).resolve().parents[1]

data_path = (
    project_dir
    / "data"
    / "Real estate valuation data set.xlsx"
)

# 2. Load the Excel dataset
df = pd.read_excel(data_path, sheet_name=0)

# 3. Rename columns for easier programming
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

# 4. Display basic information
print("Dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
print(df.info())

# 5. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 6. Check duplicate records
print("\nDuplicate property records:")
print(df.drop(columns=["record_id"]).duplicated().sum())

# 7. Display statistical information
print("\nStatistical summary:")
print(df.describe().round(2))

# 8. Define features and target
feature_columns = [
    "transaction_date",
    "house_age",
    "distance_to_mrt",
    "convenience_stores",
    "latitude",
    "longitude"
]

X = df[feature_columns]

y = df["price_per_unit_area"]

print("\nFeature matrix shape:", X.shape)
print("Target shape:", y.shape)

# 9. Calculate feature correlations
print("\nCorrelation with target:")
print(
    X.corrwith(y)
    .sort_values(ascending=False)
    .round(3)
)
