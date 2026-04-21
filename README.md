# Explainable and Fair Machine Learning System for Used Car Price Prediction

This repository contains the source code, training pipeline, and full-stack web application for a Master's degree project dealing with Explainable Artificial Intelligence (XAI) in the automotive pricing market.

## 🎯 Project Objective
The goal of this project is to provide highly accurate used car valuations while solving the "Black-Box" dilemma in modern AI. By utilizing mathematically transparent regression engines (Lasso and Linear Regression) and connecting them to a dynamic frontend interface, this system provides human-readable explanations (XAI) detailing exactly *why* a vehicle was priced the way it was.

## 🚀 Key Features
- **Dual-Model Inference:** Calculates predictions using an optimized Lasso Regression (L1-Regularized) model trained against a baseline Linear Regression module.
- **Explainable AI (XAI) Dashboard:** The Flask web interface parses regression mathematical coefficients live and graphically highlights to the user the exact features that positively or negatively influenced their car’s valuation.
- **Robust Preprocessing Pipeline:** Resolves extreme dataset variance through rigorous `Regex` string cleaning, Interquartile Range (IQR) outlier bounds filtering, and high-dimensional One-Hot Encoding (1,480+ categorical features). 
- **Automated Pipeline Training:** An ensemble training script capable of auto-generating updated `.pkl` binaries directly from the raw dataset.

## 🛠️ Technology Stack
- **Language:** Python (3.10 - 3.13.5 recommended)
- **Machine Learning Core:** `scikit-learn`, `pandas`, `numpy`
- **Backend Protocol:** `Flask` (Python Web Framework), `Flask-CORS`
- **Frontend Layer:** HTML5, Vanilla CSS (Glassmorphism), jQuery, Chart.js

## 📂 Project Structure
```bash
📁 car_price_predictor-MLproject
│
├── 📄 application.py                 # Main Flask Server & Inference API
├── 📄 car_price_ensemble_training.py # Automated Model Training Script
├── 📄 used_car.csv                   # Raw Automotive Kaggle Dataset
├── 📄 requirements.txt               # Required Python libraries
│
├── 📁 templates/
│   ├── index.html                    # Frontend Pricing Interface
│   └── insights.html                 # Global Explanability (XAI) Page
├── 📁 static/                        # CSS stylesheets & branding images
│
├── 📦 LassoModel.pkl                 # Compiled L1-Regularized Binary Brain
└── 📦 LinearModel.pkl                # Compiled Baseline Binary Brain
```

## ⚙️ Installation Guide

**1. Clone the repository and navigate into the folder:**
```bash
git clone <your-repository-url>
cd car_price_predictor-MLproject
```

**2. Create a virtual environment (Strongly Recommended):**
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Mac/Linux
```

**3. Install all required dependencies:**
```bash
pip install -r requirements.txt
```

## 🧠 How to Run the Dashboard
To start the live predictive interface on your local machine, run the Flask backend:
```bash
python application.py
```
*The server will boot on `http://127.0.0.1:5000/`. Open this link in any modern web browser (Edge, Chrome, Safari) to use the UI.*

## 📈 How to Retrain the Models
If you update the dataset (`used_car.csv`) and want the AI to learn the new market trends, run the automated ensemble script:
```bash
python car_price_ensemble_training.py
```
*This will automatically clean the new data, pit the algorithms against each other, calculate cross-validated R² metrics, and rewrite `LassoModel.pkl` and `LinearModel.pkl` with the latest mathematical logic.*

## 📌 Performance (Current Dataset)
- **Primary Model:** Lasso Regression
- **Accuracy (R² Score):** 0.6975 
- **Mean Absolute Error (MAE):** $8,265
- **Dimensionality:** 1,480+ unique categorical properties
