import json

notebook_path = 'Car_Price_Prediction.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 1: Markdown
markdown_cell = {
  "cell_type": "markdown",
  "metadata": {},
  "source": [
    "# Part 6: Comprehensive Data Visualizations\n",
    "Here we generate rich visualizations including distribution graphs, bar charts of categorical features, and an actual vs predicted simulation."
  ]
}

# Cell 2: Visualization Code
visual_code = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

sns.set(style="whitegrid")

# Load and clean data inline for visualization
df_viz = pd.read_csv('used_car.csv')
df_viz.drop_duplicates(inplace=True)

# Basic cleaning
if 'price' in df_viz.columns:
    df_viz['price'] = pd.to_numeric(df_viz['price'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)
if 'milage' in df_viz.columns:
    df_viz['milage'] = pd.to_numeric(df_viz['milage'].astype(str).str.replace(r'[^0-9]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)

# 1. Table: Top 10 Most Frequent Car Brands
print("--- Top 10 Most Frequent Car Brands ---")
top_brands = df_viz['brand'].value_counts().head(10).reset_index()
top_brands.columns = ['Brand', 'Count']
display(top_brands)

# 2. Bar Chart: Average Price by Brand
plt.figure(figsize=(12, 6))
avg_price = df_viz.groupby('brand')['price'].mean().sort_values(ascending=False).head(15)
sns.barplot(x=avg_price.values, y=avg_price.index, palette='magma')
plt.title('Top 15 Most Expensive Brands (Average Price)', fontsize=14)
plt.xlabel('Average Price ($)')
plt.ylabel('Brand')
plt.show()

# 3. Scatter Plot: Price vs Mileage
plt.figure(figsize=(10, 6))
sample_df = df_viz.sample(n=min(1000, len(df_viz)), random_state=42)
sns.scatterplot(x='milage', y='price', data=sample_df, alpha=0.5, color='teal')
plt.title('Car Price vs. Mileage (Sample of 1000 cars)', fontsize=14)
plt.xlabel('Mileage (miles)')
plt.ylabel('Price ($)')
# Add a simple trend line
m, b = np.polyfit(sample_df['milage'].dropna(), sample_df['price'].dropna(), 1)
plt.plot(sample_df['milage'], m*sample_df['milage'] + b, color='red', lw=2)
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_viz = df_viz.select_dtypes(include=[np.number])
sns.heatmap(numeric_viz.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Numerical Features', fontsize=14)
plt.show()

# 5. Actual vs Predicted (Simulation based on numeric data)
print("\\n--- Generating Actual vs Predicted Plot using Lasso ---")
numeric_df = numeric_viz.dropna()
if len(numeric_df) > 100:
    X_viz = numeric_df.drop('price', axis=1)
    y_viz = numeric_df['price']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_viz)
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y_viz, test_size=0.2, random_state=42)
    
    lasso_viz = LassoCV(cv=3).fit(X_tr, y_tr)
    preds = lasso_viz.predict(X_te)
    
    plt.figure(figsize=(8, 8))
    plt.scatter(y_te, preds, alpha=0.5, color='purple')
    plt.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], 'r--', lw=2)
    plt.title('Lasso Regression: Actual vs Predicted Prices', fontsize=14)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.show()
"""

# Convert raw string to lines
source_lines = [line + "\\n" for line in visual_code.split("\\n")]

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

print("Visualizations added to notebook!")
