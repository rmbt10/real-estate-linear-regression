# Real Estate Price Prediction — Linear Regression from Scratch

## Project Overview

An end-to-end Machine Learning project implementing Simple and Multiple Linear Regression from scratch using Python and NumPy.

The objective is to predict real estate prices per unit area based on property characteristics and geographical information, while developing a practical understanding of mathematical optimization, data preprocessing, model evaluation and inference.

## Dataset

The project uses the UCI Real Estate Valuation dataset.

- Total observations: 414
- Training observations: 331
- Testing observations: 83
- Input features: 6
- Missing values: 0
- Duplicate observations: 0

### Input Features

| Feature | Description |
|---|---|
| Transaction date | Date of the property transaction |
| House age | Property age in years |
| MRT distance | Distance to the nearest MRT station in metres |
| Convenience stores | Number of nearby convenience stores |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |

**Target:** House price per unit area, measured in 10,000 TWD per ping.

Dataset source: https://archive.ics.uci.edu/dataset/477/real+estate+valuation

Dataset citation: Yeh, I. (2018). Real Estate Valuation. UCI Machine Learning Repository. https://doi.org/10.24432/C5J30W

## Methodology

1. Dataset inspection and quality assessment.
2. Exploratory data analysis and visualization.
3. Reproducible 80/20 train/test split.
4. Simple Linear Regression using MRT distance.
5. Mathematical implementation of the cost function.
6. Gradient Descent implementation from scratch.
7. Feature standardization using training statistics.
8. Vectorized Multiple Linear Regression using NumPy.
9. Model evaluation and Scikit-learn verification.
10. Model persistence and standalone inference.

## Experimental Results

| Model | Test MAE | Test R² |
|---|---:|---:|
| Simple Linear Regression | 6.9210 | 0.5390 |
| Multiple Linear Regression | 5.3052 | 0.6811 |
| Scikit-learn Linear Regression | 5.3052 | 0.6811 |

Multiple Linear Regression reduced test MAE by approximately 23.35% compared with the single-feature model.

The custom implementation produced nearly identical predictions to Scikit-learn, with a maximum prediction difference of approximately 8.53 × 10⁻¹⁴.

## Training and Evaluation Visualizations

### Feature Correlation

![Correlation Heatmap](reports/figures/03_correlation_heatmap.png)

### Simple Linear Regression

![Initial and Trained Model](reports/figures/06_simple_regression_comparison.png)

### Multiple Linear Regression Training

![Training Loss](reports/figures/08_multiple_regression_loss.png)

### Actual vs Predicted Prices

![Predictions](reports/figures/09_multiple_actual_vs_predicted.png)

### Residual Analysis

![Residuals](reports/figures/10_multiple_residuals.png)

## Project Structure

```text
real-estate-linear-regression/
├── data/
├── models/
│   └── linear_regression.json
├── reports/
│   ├── figures/
│   └── Evaluation CSV files
├── src/
│   ├── 01_explore_data.py
│   ├── 02_eda.py
│   ├── 03_data_preprocessing.py
│   ├── 04_simple_linear_regression.py
│   ├── 05_multiple_linear_regression.py
│   └── 06_predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
python -m pip install -r requirements.txt
```

Download the original Excel dataset from UCI and place it inside the `data/` directory.

## Running the Project

Execute the following commands from the project root:

```bash
python src/01_explore_data.py
python src/02_eda.py
python src/03_data_preprocessing.py
python src/04_simple_linear_regression.py
python src/05_multiple_linear_regression.py
python src/06_predict.py
```

## Inference Example

The trained model can predict property prices without retraining by loading its saved weights, bias and feature standardization statistics.

Example input:

- Transaction date: 2013.5
- House age: 15 years
- MRT distance: 800 metres
- Convenience stores: 5
- Latitude: 24.98
- Longitude: 121.54

Predicted price: 45.2571 dataset units, equivalent to approximately 452,571 TWD per ping.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- OpenPyXL

## Limitations

The dataset is relatively small, historical and geographically limited. Linear Regression may not capture nonlinear relationships between property features and prices.

This project is intended for educational purposes and should not be used as a commercial property valuation system.

## Future Improvements

- Polynomial Regression
- Ridge and Lasso regularization
- K-fold cross-validation
- Nonlinear regression models
- Feature engineering and model optimization

## Experimental Results

All models were evaluated on the same 83 held-out test observations.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Mean Baseline | 10.9167 | 171.9696 | 13.1137 | -0.0251 |
| Simple Linear Regression | 6.9210 | 77.3440 | 8.7945 | 0.5390 |
| Multiple Linear Regression | 5.3052 | 53.5023 | 7.3145 | 0.6811 |
| Scikit-learn | 5.3052 | 53.5023 | 7.3145 | 0.6811 |

The custom Multiple Linear Regression implementation achieved:

- 23.35% reduction in MAE compared to Simple Linear Regression.
- 16.83% reduction in RMSE.
- An improvement in test R² from 0.5390 to 0.6811.
- Near-identical predictions to Scikit-learn.

### Final Model Comparison

![Model Comparison](reports/figures/11_final_model_comparison.png)
