# 🏡 House Price Prediction Using Machine Learning

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![Pandas](https://shields.io)
![Kaggle](https://shields.io)
![Status](https://shields.io)

An end-to-end, leakage-safe machine learning pipeline built to predict residential property sale prices using the **Ames Housing Dataset (Kaggle House Prices: Advanced Regression Techniques)**. This repository showcases statistical diagnostics, multicollinearity resolution, residual auditing, hyperparameter tuning, and reproducible model deployment.

---

## 📌 Key Highlights & Kaggle Performance

* **Kaggle Public Leaderboard Score:** **`0.12504` RMSLE** (evaluated on 1,459 unseen test properties).
* **Production Model Selected:** Cross-Validated **Ridge Regression (α = 31.62)** achieved a validation **RMSLE of `0.1335`** and **R² of `0.8962`**, outperforming unregularized OLS and tree-based ensembles on log-scale generalization.
* **Target Normalization:** Applying `np.log1p(SalePrice)` reduced target skewness from **`1.8829` to `0.1213`**, stabilizing variance across price quartiles.
* **Numerical Rank Resolution:** Diagnosed and resolved severe rank deficiency (κ(X) ≈ 1.72 × 10¹⁷) in the 252-feature encoded matrix, achieving full numerical rank (`219` features) and lowering the condition number to **`1477.28`**.

---

## 📊 Visual Insights & Model Benchmark

### 1. Target Distribution (Before vs. After Log Transformation)
![SalePrice Distribution](reports/figures/01_saleprice_distribution.png)

### 2. Feature-to-Feature Multicollinearity Heatmap
![Multicollinearity Heatmap](reports/figures/02_multicollinearity_heatmap.png)

### 3. Overall Model Comparison (Validation Set)
![Overall Model Comparison](reports/figures/11_overall_model_comparison.png)

### 4. Ridge Regression Residual Diagnostics
![Residual Diagnostics](reports/figures/10_ridge_residual_diagnostics.png)

---

## 🏆 Model Comparison Summary (Validation Split — 292 Properties)

Six candidate models were trained on 1,168 observations using a strictly leakage-free preprocessing pipeline and evaluated on a held-out validation split:

| Model | Regularization / Tuning | Validation MAE (\$) | Validation RMSE (\$) | Validation R² | Validation RMSLE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression (CV-Tuned)** | **α = 31.62 (L2 Penalty)** | **\$15,932** | **\$28,222** | **0.8962** | **0.1335** |
| **Ridge Regression (Baseline)** | α = 0.10 (L2 Penalty) | \$14,985 | \$26,021 | 0.9117 | 0.1342 |
| **Corrected Linear Regression** | Full-Rank OLS (219 Features) | \$15,588 | \$26,404 | 0.9091 | 0.1834 |
| **Random Forest (Tuned)** | RandomizedSearchCV (5-Fold) | Tree Ensemble | Tree Ensemble | — | — |
| **Random Forest (Regularized)** | Depth & Leaf Constrained | Tree Ensemble | Tree Ensemble | — | — |
| **Random Forest (Baseline)** | Default (`max_depth=None`) | Overfit Baseline | Overfit Baseline | — | — |

> **Selection Rationale:** While α = 0.1 yielded slightly lower dollar RMSE on the validation split, **α = 31.62** was selected strictly via 5-fold cross-validation (`Mean CV RMSE = 0.129995`) to avoid validation data leakage. Full metrics for all 6 models are available in `notebooks/model_comparison_validation.csv`.

---

## 📁 Repository Structure

```text
House-Price-Prediction-Using-Machine-Learning/
├── data/
│   ├── raw/                                # Original Kaggle train.csv, test.csv & data_description.txt
│   └── processed/                          # Cleaned datasets & garage_year_anomaly_audit.csv
├── models/
│   └── final_ridge_model.joblib            # Serialized full-data Ridge Regression pipeline
├── notebooks/
│   ├── house_price_prediction.ipynb        # End-to-end reproducible Jupyter Notebook
│   └── model_comparison_validation.csv     # Validation metrics across all 6 models
├── reports/
│   ├── figures/                            # 10 high-resolution (300 DPI) EDA & model plots
│   ├── outlier_investigation_audit.csv     # Top 10 highest-error property audit
│   └── PROJECT_REPORT_HOUSE_PRICE_PREDICTION.md                   # Complete technical project report
├── src/                                    # Modular source scripts directory
├── .gitignore                              # Git exclusion rules
├── README.md                               # Project documentation
├── requirements.txt
└── submission.csv                          # Final Kaggle submission (Score: 0.12504)
```

---

## ⚙️ Quickstart & Reproducibility

### 1. Clone the Repository
```bash
git clone https://github.com/shavaiz-aitech/House-Price-Prediction-Using-Machine-Learning.git

### 2. Navigate to the project directory
```bash
cd House-Price-Prediction-Using-Machine-Learning
```

### 3. Install Dependencies
```bash
pip install numpy pandas scikit-learn matplotlib seaborn statsmodels scipy joblib
```

### 4. Run Inference Using the Saved Model
```python

import joblib
import numpy as np

# Load trained Ridge model
model = joblib.load("models/final_ridge_model.joblib")

# Predict in log-space and convert back to USD
pred_log = model.predict(X_processed)
pred_usd = np.expm1(pred_log)
```

---

## Author

**Chaudhary Shavaiz Ahmed Warraich**

Mechanical Engineering | Machine Learning | Python | Engineering Optimization | Manufacturing Analytics

Research interests include additive manufacturing, predictive modelling, AI-based engineering optimization, and intelligent manufacturing.
