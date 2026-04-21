import os
import sys

# Setup local libs — must be first
_local_site_packages = os.path.join(os.getcwd(), ".ml_libs")
if os.path.isdir(_local_site_packages):
    if _local_site_packages in sys.path:
        sys.path.remove(_local_site_packages)
    sys.path.insert(0, _local_site_packages)

import json
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from used_car_model_utils import clean_features, clean_price
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib

# -------------------------------------------------------
# STEP 1: Load & Prepare Data
# -------------------------------------------------------
print("--- Step 1: Loading Data ---")
df = pd.read_csv('used_car.csv')
X = clean_features(df)
y = clean_price(df['price'])

# IQR filtering on target
Q1, Q3 = y.quantile(0.25), y.quantile(0.75)
IQR = Q3 - Q1
mask = (y >= Q1 - 1.5 * IQR) & (y <= Q3 + 1.5 * IQR)
X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
print(f"Dataset ready: {X.shape[0]} samples, {X.shape[1]} features")

# Define categorical vs numeric columns (from clean_features output)
CAT_COLS = ['brand', 'fuel_type', 'transmission', 'ext_col', 'int_col']
NUM_COLS = ['model_year', 'milage_num', 'engine_hp', 'engine_liters',
            'engine_cylinders', 'has_accident', 'clean_title_flag']

# Keep only relevant columns
X = X[CAT_COLS + NUM_COLS]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build preprocessing step (ColumnTransformer)
preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS),
    ('num', StandardScaler(), NUM_COLS)
])

# -------------------------------------------------------
# STEP 2: LINEAR REGRESSION BASELINE
# -------------------------------------------------------
print("\n--- Step 2: Linear Regression (Baseline) ---")
lr_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('regression', LinearRegression())
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)

lr_mae  = mean_absolute_error(y_test, lr_preds)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_r2   = r2_score(y_test, lr_preds)
print(f"  MAE  : ${lr_mae:,.2f}")
print(f"  RMSE : ${lr_rmse:,.2f}")
print(f"  R²   : {lr_r2:.4f}")

# -------------------------------------------------------
# STEP 3: LASSO REGRESSION (REGULARISED)
# -------------------------------------------------------
print("\n--- Step 3: Lasso Regression (Regularised, alpha=1.0) ---")
lasso_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('regression', Lasso(alpha=1.0, max_iter=5000, random_state=42))
])
lasso_pipeline.fit(X_train, y_train)
lasso_preds = lasso_pipeline.predict(X_test)

lasso_mae  = mean_absolute_error(y_test, lasso_preds)
lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_preds))
lasso_r2   = r2_score(y_test, lasso_preds)
print(f"  MAE  : ${lasso_mae:,.2f}")
print(f"  RMSE : ${lasso_rmse:,.2f}")
print(f"  R²   : {lasso_r2:.4f}")

# -------------------------------------------------------
# STEP 4: RANDOM FOREST REGRESSION (NON-LINEAR)
# -------------------------------------------------------
print("\n--- Step 4: Random Forest (Ensemble) ---")
rf_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('regression', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)

rf_mae  = mean_absolute_error(y_test, rf_preds)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
rf_r2   = r2_score(y_test, rf_preds)
print(f"  MAE  : ${rf_mae:,.2f}")
print(f"  RMSE : ${rf_rmse:,.2f}")
print(f"  R²   : {rf_r2:.4f}")

# -------------------------------------------------------
# STEP 5: COMPARISON SUMMARY
# -------------------------------------------------------
print("\n--- Step 5: Model Comparison ---")
print(f"{'Model':<35} {'MAE':>10} {'RMSE':>10} {'R²':>8}")
print("-" * 65)
print(f"{'Linear Regression (Baseline)':<35} ${lr_mae:>9,.0f} ${lr_rmse:>9,.0f} {lr_r2:>8.4f}")
print(f"{'Lasso Regression (Regularised)':<35} ${lasso_mae:>9,.0f} ${lasso_rmse:>9,.0f} {lasso_r2:>8.4f}")
print(f"{'Random Forest (Ensemble)':<35} ${rf_mae:>9,.0f} ${rf_rmse:>9,.0f} {rf_r2:>8.4f}")

# -------------------------------------------------------
# STEP 6: SAVE MODELS FOR DASHBOARD COMPARISON
# -------------------------------------------------------
print("\n--- Step 6: Saving Artefacts (All Models) ---")

joblib.dump(lr_pipeline, 'LinearModel.pkl')
print("  [OK] LinearModel.pkl saved")
joblib.dump(lasso_pipeline, 'LassoModel.pkl')
print("  [OK] LassoModel.pkl saved")
joblib.dump(rf_pipeline, 'RandomForestModel.pkl')
print("  [OK] RandomForestModel.pkl saved")

# Also dump RandomForest to ProductionModel.pkl as it's likely the best
joblib.dump(rf_pipeline, 'ProductionModel.pkl')

metrics = {
    "linear": {
      "mae": round(lr_mae, 2),
      "rmse": round(lr_rmse, 2),
      "r2": round(lr_r2, 4),
      "name": "Linear Regression"
    },
    "lasso": {
      "alpha": 1.0,
      "mae": round(lasso_mae, 2),
      "rmse": round(lasso_rmse, 2),
      "r2": round(lasso_r2, 4),
      "name": "Lasso Regression"
    },
    "random_forest": {
      "trees": 100,
      "mae": round(rf_mae, 2),
      "rmse": round(rf_rmse, 2),
      "r2": round(rf_r2, 4),
      "name": "Random Forest"
    }
}
with open('training_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print("  [OK] training_metrics.json saved")
print("\n[COMPLETE] Training finished successfully.")
