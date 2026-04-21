import os
import sys

# Setup local libs if running in this environment (Optional for Colab/Notebook)
_local_site_packages = os.path.join(os.getcwd(), ".ml_libs")
if os.path.isdir(_local_site_packages) and _local_site_packages not in sys.path:
    sys.path.insert(0, _local_site_packages)

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Optional visualization imports
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set(style="whitegrid")
    PLOTTING_ENABLED = True
except ImportError:
    PLOTTING_ENABLED = False
    print("Warning: matplotlib or seaborn not found. Plotting will be skipped.")

data_path = 'used_car.csv' 
if not os.path.exists(data_path):
    print(f"Error: {data_path} not found.")
    sys.exit(1)

df = pd.read_csv(data_path)
print("Initial Data Shape:", df.shape)

# --- 1: Cleaning ---
print("\n--- 1: Cleaning ---")
# Remove duplicates
df.drop_duplicates(inplace=True)

# Separate numeric and categorical
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

# Handle Nulls (Median for numeric, Mode for categorical)
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Strip units and convert types
# milage extraction (e.g. 150,000 mi -> 150000)
if 'milage' in df.columns:
    df['milage'] = pd.to_numeric(df['milage'].astype(str).str.replace(r'[^0-9]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)

# price cleaning
if 'price' in df.columns:
    df['price'] = pd.to_numeric(df['price'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)

# Outlier handling for price: IQR method
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]
print(f"Dataset shape after Cleaning: {df.shape}")


# --- 2: Preprocessing ---
print("\n--- 2: Preprocessing ---")

# Car Age derived from model_year
current_year = datetime.now().year
if 'model_year' in df.columns:
    df['car_age'] = current_year - df['model_year']
    df.drop('model_year', axis=1, inplace=True)

# Remove High Cardinality Columns for Standard Linear models
if 'model' in df.columns and df['model'].nunique() > 150:
    df.drop('model', axis=1, inplace=True)

df_preprocessed = df.copy() # Store a clean preprocessed copy before heavy transformations for EDA


# --- 3: Exploratory Data Analysis (EDA) ---
print("\n--- 3: EDA (Exploratory Data Analysis) ---")
print("Cleaned & Preprocessed Data Types:")
print(df_preprocessed.dtypes)
print("\nDescriptive Statistics (Numerical):")
print(df_preprocessed.describe())
print("\nCategorical Distributions (Top 5 per column):")
for col in df_preprocessed.select_dtypes(include=['object']).columns:
    print(f"\n{col}:")
    print(df_preprocessed[col].value_counts().head(5))


# --- 4: Visualization ---
print("\n--- 4: Visualization ---")
if PLOTTING_ENABLED:
    # 1. Price Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df_preprocessed['price'], kde=True, color='blue')
    plt.title('Distribution of Car Prices (Post-Cleaning)')
    plt.xlabel('Price ($)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('price_distribution_clean.png')
    print("Saved -> price_distribution_clean.png")

    # 2. Correlation Heatmap (for numerical features)
    numeric_df = df_preprocessed.select_dtypes(include=[np.number])
    if not numeric_df.empty and len(numeric_df.columns) > 1:
        plt.figure(figsize=(8, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
        plt.title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png')
        print("Saved -> correlation_heatmap.png")


# --- Continue Preprocessing for Modeling (One-Hot & Scaling) ---
# Apply One-Hot Encoding (drop_first=True)
df_final = pd.get_dummies(df_preprocessed, drop_first=True)

X = df_final.drop('price', axis=1)
y = df_final['price']

# Multicollinearity check (Drop features with correlation > 0.95)
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
X.drop(to_drop, axis=1, inplace=True)
print(f"\nDropped features due to high correlation: {to_drop}")

# Apply StandardScaler
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)


# --- 5: Model Training ---
print("\n--- 5: Model Training ---")
# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"X_train Shape: {X_train.shape}, X_test Shape: {X_test.shape}")

# Linear Regression
print("Training Linear Regression Baseline...")
lr_mod = LinearRegression()
lr_mod.fit(X_train, y_train)

# Lasso Regression with 5-fold CV
print("Training Lasso Regularization (LassoCV)...")
ls_mod = LassoCV(cv=5, random_state=42, max_iter=2000)
ls_mod.fit(X_train, y_train)
print(f"Optimal Alpha for Lasso: {ls_mod.alpha_}")

# Model Evaluation
def get_metrics(model, X_test, y_test):
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    return mae, rmse, r2, predictions

lr_mae, lr_rmse, lr_r2, lr_preds = get_metrics(lr_mod, X_test, y_test)
ls_mae, ls_rmse, ls_r2, ls_preds = get_metrics(ls_mod, X_test, y_test)

comparison_table = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'R2 Score'],
    'Linear Regression': [lr_mae, lr_rmse, lr_r2],
    'Lasso Regression': [ls_mae, ls_rmse, ls_r2]
})
print("\nModel Evaluation Results:")
print(comparison_table.to_string(index=False))

# Post-Prediction Analysis Visualizations
if PLOTTING_ENABLED:
    # Actual vs Predicted Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    ax1.scatter(y_test, lr_preds, alpha=0.5, color='blue')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_title('Linear Regression: Actual vs Predicted')
    
    ax2.scatter(y_test, ls_preds, alpha=0.5, color='green')
    ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax2.set_title('Lasso Regression: Actual vs Predicted')
    plt.savefig('actual_vs_predicted.png')
    print("Saved -> actual_vs_predicted.png")

# Save the Best Model
if ls_r2 >= lr_r2:
    best = ls_mod
    reason = f"higher R2 Score ({ls_r2:.4f})"
    name = "Lasso Regression"
else:
    best = lr_mod
    reason = f"higher R2 Score ({lr_r2:.4f})"
    name = "Linear Regression"

joblib.dump(best, 'BestModel.pkl')
print(f"\nResult: Automatically saved {name} as BestModel.pkl because of {reason}")
