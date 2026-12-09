# Laptop Price Prediction using Ensemble Learning

Predicts laptop prices from hardware specifications, comparing 9 regression models and a stacking ensemble in scikit-learn pipelines.

## Dataset

Laptop Price dataset from Kaggle (`laptop_data.csv`, 1,303 laptops × 12 columns: company, type, screen size and resolution, CPU, RAM, storage, GPU, OS, weight, price). The CSV is not included; the notebook reads it from `../input/laptop-price-dataset/laptop_data.csv` (Kaggle path) — change that line to your local path.

## Feature engineering

- Parsed RAM and weight into numbers.
- From the screen-resolution text: `Touchscreen` and `Ips` flags, X/Y resolution, and **PPI** = √(X² + Y²) / inches.
- Grouped CPUs into brand families, extracted the GPU brand, and grouped operating systems into Windows / Mac / Others.
- Split the memory string into HDD, SSD, Hybrid and Flash storage sizes.
- Modelled **log(price)**, which removes the price distribution's right skew.

## Models (test set, target = log price)

| Model | R² | MAE |
|---|---|---|
| Linear Regression | 0.807 | 0.210 |
| Ridge (α=10) | 0.813 | 0.209 |
| Lasso (α=0.001) | 0.807 | 0.211 |
| KNN (k=3) | 0.802 | 0.193 |
| Decision Tree (depth 8) | 0.835 | 0.183 |
| Random Forest | 0.887 | 0.159 |
| AdaBoost | 0.787 | 0.232 |
| Gradient Boosting | 0.881 | 0.160 |
| XGBoost | 0.881 | 0.165 |
| **Stacking (RF, GBM, XGBoost, KNN, Decision Tree → Ridge)** | **0.889** | **0.160** |

Every model uses the same `ColumnTransformer` (one-hot encoding of the categorical columns) inside a `Pipeline`.

## Run

```bash
pip install -r requirements.txt
jupyter notebook laptop-price-prediction.ipynb
```

## Author

Shubham Meena · B.Tech, IIT (BHU) Varanasi
