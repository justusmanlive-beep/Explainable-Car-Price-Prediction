import json
import os
import subprocess
import sys

def md(text):
    return {
      "cell_type": "markdown",
      "metadata": {},
      "source": [line + "\n" for line in text.split('\n')]
    }

def code(text):
    return {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [line + "\n" for line in text.split('\n')]
    }

cells = []

# --- Header ---
cells.append(md("""# Master's Project: Car Price Predictor ML Analysis
**Research Objective:** Explainable & Fair Machine Learning System.
This notebook follows the strict structural pipeline: Cleaning -> Preprocessing -> EDA -> Visualization -> Model Training."""))

# --- Imports ---
cells.append(code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

sns.set(style="whitegrid")

# Load Dataset
df = pd.read_csv('used_car.csv')
print("Initial Data Shape:", df.shape)"""))

# --- Step 1: Cleaning ---
cells.append(md("""## 1. Cleaning Phase
Handling duplicates, handling missing values, standardizing textual strings (mileage and price format), and removing statistical outliers."""))
cells.append(code("""df.drop_duplicates(inplace=True)

# Separate numeric and categorical
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

# Handle Nulls
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Strip units securely
if 'milage' in df.columns:
    df['milage'] = pd.to_numeric(df['milage'].astype(str).str.replace(r'[^0-9]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)
if 'price' in df.columns:
    df['price'] = pd.to_numeric(df['price'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)

# Outlier handling for price: IQR method
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['price'] >= (Q1 - 1.5 * IQR)) & (df['price'] <= (Q3 + 1.5 * IQR))]

print(f"Dataset shape after Cleaning: {df.shape}")"""))

# --- Step 2: Preprocessing ---
cells.append(md("""## 2. Preprocessing
Engineering new features like `car_age` from `model_year` and dropping extreme high cardinality features that could crash standard linear models."""))
cells.append(code("""# Car Age
current_year = datetime.now().year
if 'model_year' in df.columns:
    df['car_age'] = current_year - df['model_year']
    df.drop('model_year', axis=1, inplace=True)

# Remove High Cardinality Columns
if 'model' in df.columns and df['model'].nunique() > 150:
    df.drop('model', axis=1, inplace=True)

# Save preprocessed frame untouched for easy EDA
df_preprocessed = df.copy()
print("Preprocessing completed properly.")"""))

# --- Step 3: EDA ---
cells.append(md("""## 3. Exploratory Data Analysis (EDA)
Analyzing the structural shapes, datatypes, and numerical statistics of the freshly cleaned DataFrame."""))
cells.append(code("""print("Cleaned & Preprocessed Data Types:")
print(df_preprocessed.dtypes)
print("\\nDescriptive Statistics (Numerical):")
display(df_preprocessed.describe())
print("\\nCategorical Distributions (Top 5 per column):")
for col in df_preprocessed.select_dtypes(include=['object']).columns:
    print(f"\\n{col}:")
    print(df_preprocessed[col].value_counts().head(5))"""))

# --- Step 4: Visualization ---
cells.append(md("""## 4. Visualizations
An interactive graphical breakdown of the statistical behavior within the dataset."""))
cells.append(code("""# 1. Bar Chart: Average Price by Brand
plt.figure(figsize=(12, 6))
avg_price = df_preprocessed.groupby('brand')['price'].mean().sort_values(ascending=False).head(15)
sns.barplot(x=avg_price.values, y=avg_price.index, palette='magma')
plt.title('Top 15 Most Expensive Brands (Average Price)', fontsize=14)
plt.xlabel('Average Price ($)')
plt.ylabel('Brand')
plt.show()

# 2. Scatter Plot: Price vs Mileage
plt.figure(figsize=(10, 6))
sample_df = df_preprocessed.sample(n=min(1000, len(df_preprocessed)), random_state=42)
sns.scatterplot(x='milage', y='price', data=sample_df, alpha=0.5, color='teal')
plt.title('Car Price vs. Mileage (Sample of 1000 cars)', fontsize=14)
plt.xlabel('Mileage (miles)')
plt.ylabel('Price ($)')
# Add a simple trend line
valid_pts = sample_df.dropna(subset=['milage', 'price'])
m, b = np.polyfit(valid_pts['milage'], valid_pts['price'], 1)
plt.plot(valid_pts['milage'], m*valid_pts['milage'] + b, color='red', lw=2)
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_viz = df_preprocessed.select_dtypes(include=[np.number])
sns.heatmap(numeric_viz.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Numerical Features', fontsize=14)
plt.show()"""))

# --- Step 5: Model Training ---
cells.append(md("""## 5. Model Training (Linear vs Lasso)
Implementing predictive regression models on normalized polynomial variables across a split subset."""))
cells.append(code("""# Dummies and Scaling
df_final = pd.get_dummies(df_preprocessed, drop_first=True)
X = df_final.drop('price', axis=1)
y = df_final['price']

# Standardize
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")

# Linear
lr_mod = LinearRegression()
lr_mod.fit(X_train, y_train)
lr_preds = lr_mod.predict(X_test)
lr_r2 = r2_score(y_test, lr_preds)

# Lasso
ls_mod = LassoCV(cv=5, random_state=42, max_iter=2000)
ls_mod.fit(X_train, y_train)
ls_preds = ls_mod.predict(X_test)
ls_r2 = r2_score(y_test, ls_preds)

comparison = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'R2 Score'],
    'Linear Regression': [mean_absolute_error(y_test, lr_preds), np.sqrt(mean_squared_error(y_test, lr_preds)), lr_r2],
    'Lasso Regression': [mean_absolute_error(y_test, ls_preds), np.sqrt(mean_squared_error(y_test, ls_preds)), ls_r2]
})
display(comparison)

# Actual vs Predicted Plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
ax1.scatter(y_test, lr_preds, alpha=0.5, color='blue')
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax1.set_title('Linear Regression: Actual vs Predicted')
ax2.scatter(y_test, ls_preds, alpha=0.5, color='green')
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax2.set_title(f'Lasso Regression (R2={ls_r2:.4f}): Actual vs Predicted')
plt.show()"""))

notebook_skeleton = {
 "cells": cells,
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {"name": "ipython", "version": 3},
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('Car_Price_Prediction.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook_skeleton, f, indent=1)

print("Notebook thoroughly rebuilt successfully.")

# Run the notebook iteratively
try:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(os.getcwd(), ".ml_libs")
    cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "Car_Price_Prediction.ipynb"]
    print("Executing the new notebook... This might take up to 30 seconds.")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode == 0:
        print("Success! The notebook is now populated with perfectly rendered graphs and stats.")
    else:
        print(f"Error Code: {result.returncode}")
        print(result.stderr)
except Exception as e:
    print(f"Subprocess failure: {e}")
