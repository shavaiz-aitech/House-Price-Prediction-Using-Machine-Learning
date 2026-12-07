# Technical Project Report: Residential House Price Prediction Using Machine Learning

**Project:** Kaggle House Prices — Advanced Regression Techniques  
**Final Evaluation Metric:** Root Mean Squared Logarithmic Error (RMSLE)  
**Kaggle Public Leaderboard Score:** `0.12504`  
**Selected Production Model:** L2-Regularized Ridge Regression (`alpha = 31.6228`)

---

## 1. Executive Summary & Problem Statement

Accurately estimating residential real estate prices requires modeling complex interactions across physical dimensions, construction quality, neighborhood effects, and temporal renovations. Using the **Ames Housing Dataset** (`1,460` training observations and `1,459` test observations across `79` explanatory features), this project establishes a statistically rigorous, leakage-free machine learning pipeline to predict `SalePrice` while minimizing percentage errors across both low-cost and luxury homes.

---

## 2. Exploratory Data Analysis (EDA) & Anomaly Auditing

### 2.1 Target Distribution & Skewness Correction
* **Raw Target Statistics:** Mean = `$180,921.20`, Median = `$163,000.00`, Standard Deviation = `$79,442.50`, Range = `$34,900` to `$755,000`.
* **Skewness Resolution:** Raw `SalePrice` exhibited strong positive skewness (`1.8829`). Applying a natural logarithmic transformation (`np.log1p(SalePrice)`) reduced skewness to **`0.1213`**, aligning the target distribution with linear model normality assumptions (`reports/figures/01_saleprice_distribution.png`).

### 2.2 Outlier & Structural Missingness Diagnostics
* **IQR Outlier Audit:** Using the 1.5 × IQR threshold (`Upper Bound = $340,037.50`), `61` properties (`4.18%`) were flagged as upper-tail outliers (`reports/figures/04_saleprice_iqr_outliers.png`). Inspection confirmed these represent legitimate high-quality luxury properties (`OverallQual` 8–10) rather than data entry errors, so they were retained to preserve real-world generalization (`reports/figures/03_outlier_characteristics.png`).
* **Domain-Specific Missingness:** Missing values in features such as `PoolQC`, `Alley`, `Fence`, and `GarageYrBlt` (`0` indicating absence of a garage, audited in `data/processed/audit/garage_year_anomaly_audit.csv`) were distinguished from true missing values and handled without data leakage.

### 2.3 Correlation & Multicollinearity (VIF) Audit
* Top predictors correlated with `SalePrice` included `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, and `TotalBsmtSF` (`reports/figures/05_top15_saleprice_correlations.png`).
* Feature-to-feature correlation matrices (`reports/figures/02_multicollinearity_heatmap.png`) and Variance Inflation Factor (VIF) diagnostics (`reports/figures/07_vif_analysis.png`) revealed severe collinearity among redundant area and garage features (`VIF > 10`), motivating L2 regularization.

---

## 3. Feature Taxonomy & Leakage-Safe Preprocessing

All `79` model features were audited and partitioned into four distinct behavioral groups:
1. **Ordinal Features (17):** Quality and condition ratings (`OverallQual`, `ExterQual`, `BsmtQual`, etc.) mapped to ordered numerical scales.
2. **Nominal Features (29):** Unordered categories (`Neighborhood`, `MSSubClass`, `SaleCondition`, etc.) encoded via `OneHotEncoder(handle_unknown="ignore")`.
3. **Continuous & Discrete Numerical Features (28):** `19` continuous physical measurements (`GrLivArea`, `LotArea`, etc.) and `9` discrete counts (`FullBath`, `GarageCars`, etc.) scaled via `StandardScaler`.
4. **Temporal & Calendar Features (5):** `3` construction/remodel year features (`YearBuilt`, `YearRemodAdd`, `GarageYrBlt`) and `2` sale calendar features (`MoSold`, `YrSold`).

**Numerical Rank Fix:** During baseline Ordinary Least Squares (OLS) testing, dummy variable collinearity caused extreme coefficient instability (`condition number κ(X) ≈ 1.72 × 10¹⁷`) and `expm1` overflow. Pruning linearly dependent columns restored full matrix rank (`219` features, `rank deficiency = 0`) and reduced the condition number to **`1477.28`**.

---

## 4. Model Development, Tuning & Validation

### 4.1 Hyperparameter Optimization
* **Ridge Regression:** Evaluated across a logarithmic grid of `alpha` values using 5-fold cross-validation (`reports/figures/09_ridge_alpha_cv_rmse.png`), revealing a clear U-shaped bias-variance trade-off with minimum CV RMSE (`0.129995`) at **`alpha = 31.62`**.
* **Random Forest Regressor:** Baseline unpruned trees (`max_depth=None`, average depth `20.35`, ~`717` leaves) overfit the training set (`R² gap = 0.0971`). Controlled tuning via `RandomizedSearchCV` (30 candidates × 5 folds = 150 fits) constrained depth and leaf size to improve generalization.

### 4.2 Validation Performance Benchmark
On the held-out 20% validation set (`292` observations), **Ridge Regression (`alpha = 31.62`)** achieved the lowest validation **RMSLE (`0.1335`)**, outperforming Corrected OLS (`0.1834`) and Random Forest variants (`reports/figures/11_overall_model_comparison.png`).

---

## 5. Error & Residual Diagnostics

To evaluate model reliability across price tiers, formal residual diagnostics were conducted (`reports/figures/10_ridge_residual_diagnostics.png`):
* **Breusch–Pagan Heteroscedasticity Test:** `LM Statistic = 48.315` (`p = 3.63 × 10⁻¹²`), confirming non-constant error variance across price tiers.
* **Quartile Error Breakdown:** Predictions in Q1–Q3 (`< $214,000`) exhibited tight errors (`MAE $10.4k–$13.5k`), whereas Q4 luxury properties (`> $214,000`) showed higher error (`MAE = $26,306`, `Mean Residual = +$15,322`), indicating mild underprediction at the extreme upper tail (`reports/outlier_investigation_audit.csv`).

---

## 6. Deployment & Future Recommendations

1. **Final Artifact Generation:** The verified preprocessing pipeline and `Ridge(alpha=31.6227766)` model were retrained on all `1,460` training records, serialized to `models/final_ridge_model.joblib`, and used to generate `submission.csv` (`Kaggle Public RMSLE = 0.12504`).
2. **Next-Phase Enhancements:** Incorporating gradient boosted decision trees (**XGBoost / LightGBM**) stacked with Ridge Regression and engineering interaction terms (`TotalSF`, `TotalBathrooms`) is recommended to further reduce upper-quartile luxury underprediction.
