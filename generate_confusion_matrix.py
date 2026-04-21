import os
import sys

# Setup local libs — must be first
_local_site_packages = os.path.join(os.getcwd(), ".ml_libs")
if os.path.isdir(_local_site_packages):
    if _local_site_packages in sys.path:
        sys.path.remove(_local_site_packages)
    sys.path.insert(0, _local_site_packages)

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from used_car_model_utils import clean_features, clean_price
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# -------------------------------------------------------
# STEP 1: Load Data & Bin Target (Classification Prep)
# -------------------------------------------------------
print("--- Step 1: Loading Data and Categorizing Prices ---")
df = pd.read_csv('used_car.csv')
X = clean_features(df)
y_continuous = clean_price(df['price'])

# Remove same outliers to stay consistent with main model
Q1, Q3 = y_continuous.quantile(0.25), y_continuous.quantile(0.75)
IQR = Q3 - Q1
mask = (y_continuous >= Q1 - 1.5 * IQR) & (y_continuous <= Q3 + 1.5 * IQR)
X, y_continuous = X[mask].reset_index(drop=True), y_continuous[mask].reset_index(drop=True)

# Important: Bin the continuous prices into Tiers so we can run Classification metrics!
# Budget: < $15k, Standard: $15k-$35k, Luxury: > $35k
bins = [0, 15000, 35000, np.inf]
labels = ["Budget", "Standard", "Luxury"]
y_categorical = pd.cut(y_continuous, bins=bins, labels=labels)

CAT_COLS = ['brand', 'fuel_type', 'transmission', 'ext_col', 'int_col']
NUM_COLS = ['model_year', 'milage_num', 'engine_hp', 'engine_liters',
            'engine_cylinders', 'has_accident', 'clean_title_flag']
X = X[CAT_COLS + NUM_COLS]

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS),
    ('num', StandardScaler(), NUM_COLS)
])

# -------------------------------------------------------
# STEP 2: Random Forest Classification Pipeline
# -------------------------------------------------------
print("--- Step 2: Training Random Forest Classifier ---")
clf_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

clf_pipeline.fit(X_train, y_train)
y_preds = clf_pipeline.predict(X_test)

# -------------------------------------------------------
# STEP 3: Print Confusion Matrix for User Screenshot
# -------------------------------------------------------
print("\n" + "="*50)
print("             CONFUSION MATRIX")
print("="*50)
print(f"Categories: {labels}\n")

cm = confusion_matrix(y_test, y_preds, labels=labels)

# Print Matrix Formatting
print(f"{'':>12} | {labels[0]:^10} | {labels[1]:^10} | {labels[2]:^10}")
print("-" * 50)
for i, true_label in enumerate(labels):
    row = " | ".join([f"{cm[i][j]:^10}" for j in range(len(labels))])
    print(f"{true_label:>12} | {row}")

print("\n" + "="*50)
print("          CLASSIFICATION ACCURACY REPORT")
print("="*50)
print(classification_report(y_test, y_preds, target_names=labels))
print("\n[COMPLETE] Matrix Generated Successfully!")
