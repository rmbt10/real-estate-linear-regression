
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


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
# 2. LOAD AND PREPARE DATA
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

target = "price_per_unit_area"

X = df[features]
y = df[target]

print("Dataset loaded successfully!")
print("Feature matrix:", X.shape)
print("Target:", y.shape)


# ==========================================
# 3. VISUALIZE TARGET DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 5))

plt.hist(y, bins=25, edgecolor="black")

plt.title("Distribution of Real Estate Prices")
plt.xlabel("Price per Unit Area")
plt.ylabel("Number of Properties")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "01_target_distribution.png",
    dpi=200
)

plt.show()
plt.close()


# ==========================================
# 4. FEATURE VS TARGET SCATTER PLOTS
# ==========================================

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, feature in zip(axes.flat, features):

    ax.scatter(
        X[feature],
        y,
        alpha=0.65
    )

    ax.set_title(f"{feature} vs Property Price")
    ax.set_xlabel(feature)
    ax.set_ylabel("Price per Unit Area")
    ax.grid(alpha=0.3)

fig.suptitle(
    "Relationship Between Features and Property Prices",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "02_feature_relationships.png",
    dpi=200
)

plt.show()
plt.close()


# ==========================================
# 5. CORRELATION HEATMAP
# ==========================================

correlation_matrix = df[
    features + [target]
].corr()

fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(correlation_matrix.columns)))
ax.set_yticks(range(len(correlation_matrix.columns)))

ax.set_xticklabels(
    correlation_matrix.columns,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(correlation_matrix.columns)

# Display correlation values inside the heatmap
for i in range(len(correlation_matrix)):
    for j in range(len(correlation_matrix)):
        ax.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

fig.colorbar(
    image,
    ax=ax,
    label="Pearson Correlation"
)

ax.set_title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "03_correlation_heatmap.png",
    dpi=200
)

plt.show()
plt.close()


# ==========================================
# 6. DETECT POTENTIAL TARGET OUTLIERS
# ==========================================

Q1 = y.quantile(0.25)
Q3 = y.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (y < lower_limit) |
    (y > upper_limit)
]

print("\nOutlier Analysis")
print("----------------")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)
print("Potential outliers:", len(outliers))

print(
    outliers[
        ["record_id", target]
    ]
)


# ==========================================
# 7. TARGET BOXPLOT
# ==========================================

plt.figure(figsize=(8, 5))

plt.boxplot(y)

plt.title("Boxplot of Property Prices")
plt.ylabel("Price per Unit Area")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "04_target_boxplot.png",
    dpi=200
)

plt.show()
plt.close()


# ==========================================
# 8. SAVE CORRELATION REPORT
# ==========================================

correlations = (
    X.corrwith(y)
    .sort_values(ascending=False)
)

correlations.to_csv(
    PROJECT_DIR
    / "reports"
    / "target_correlations.csv",
    header=["pearson_correlation"]
)

print("\nEDA completed successfully!")
print("Figures saved in:", FIGURES_DIR)
print("Correlation report saved in reports/")
