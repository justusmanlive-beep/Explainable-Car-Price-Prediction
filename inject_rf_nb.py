import json
import os

notebook_path = 'Car_Price_Prediction.ipynb'

if not os.path.exists(notebook_path):
    print(f"Error: {notebook_path} not found.")
    exit(1)

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 1: Markdown for Random Forest
markdown_cell = {
  "cell_type": "markdown",
  "metadata": {},
  "source": [
    "# Part 7: Advanced Architecture (Random Forest Ensemble)\n",
    "Linear regression inherently struggles with high cardinality nominal features. Here we deploy a deeply structured Random Forest framework natively to map complex depreciation boundaries and visualize the high-variance accuracy."
  ]
}

# Cell 2: Random Forest Visualization Code
rf_code = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load data natively securely
df_viz = pd.read_csv('used_car.csv')
df_viz.drop_duplicates(inplace=True)

# Format the absolute price and milage boundaries
if 'price' in df_viz.columns:
    df_viz['price'] = pd.to_numeric(df_viz['price'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)
if 'milage' in df_viz.columns:
    df_viz['milage'] = pd.to_numeric(df_viz['milage'].astype(str).str.replace(r'[^0-9]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)

print("\\n--- Building Advanced Random Forest Ensemble ---")
# Drop absolute nans for a stable tree build
df_rf = df_viz.dropna()

if len(df_rf) > 100:
    X_rf = df_rf.drop('price', axis=1)
    y_rf = df_rf['price']
    
    # Filter target variance logically using IQR
    Q1, Q3 = y_rf.quantile(0.25), y_rf.quantile(0.75)
    IQR = Q3 - Q1
    mask = (y_rf >= Q1 - 1.5 * IQR) & (y_rf <= Q3 + 1.5 * IQR)
    X_rf, y_rf = X_rf[mask], y_rf[mask]
    
    # Automatically map non-linear characteristics safely
    categorical_cols = X_rf.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = X_rf.select_dtypes(include=[np.number]).columns.tolist()
    
    X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X_rf, y_rf, test_size=0.2, random_state=42)
    
    # Engineer categorical thresholds securely natively inside pipeline
    preprocessor_rf = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Random Forest architecture mapped for visual demonstration
    pipeline_rf = Pipeline(steps=[
        ('preprocessor', preprocessor_rf),
        ('regressor', RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1))
    ])
    
    print("Training Random Forest Architecture... (this may take 1-2 minutes)")
    pipeline_rf.fit(X_train_rf, y_train_rf)
    
    preds_rf = pipeline_rf.predict(X_test_rf)
    rf_r2 = r2_score(y_test_rf, preds_rf)
    print(f"Random Forest successfully converged! Test R² Score: {rf_r2:.4f}")
    
    # Validation Scatter Plot (Actual vs Predicted)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test_rf, preds_rf, alpha=0.5, color='green')
    plt.plot([y_test_rf.min(), y_test_rf.max()], [y_test_rf.min(), y_test_rf.max()], 'r--', lw=2)
    plt.title(f'Random Forest Regressor (R²: {rf_r2*100:.2f}%)\\nActual vs Predicted Prices', fontsize=14)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.show()
else:
    print("Insufficient raw structural data remaining to build complete Random Forest.")
"""

# Convert raw string to lines
source_lines = [line + "\\n" for line in rf_code.split("\\n")]

code_cell = {
  "cell_type": "code",
  "execution_count": None,
  "metadata": {},
  "outputs": [],
  "source": source_lines
}

nb['cells'].append(markdown_cell)
nb['cells'].append(code_cell)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Random Forest architecture and visual block physically injected into Jupyter Notebook!")
