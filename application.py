import os
import sys

_local_site_packages = os.path.join(os.path.dirname(__file__), ".ml_libs")
if os.path.isdir(_local_site_packages):
    if _local_site_packages in sys.path:
        sys.path.remove(_local_site_packages)
    sys.path.insert(0, _local_site_packages)

from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_cors import CORS, cross_origin
import pickle
import pandas as pd
import numpy as np
import joblib
from functools import wraps

def safe_expm1(y):
    # Clip logs at 20 before expm1 to avoid infinite values
    return np.expm1(np.clip(y, None, 20))

app = Flask(__name__)
app.secret_key = 'car_predictor_premium_secret'
app.config['TEMPLATES_AUTO_RELOAD'] = True
cors = CORS(app)

# Authentication Decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Load the production-ready pipelines
models = {}
try:
    models['lasso'] = joblib.load('LassoModel.pkl')
    print("[OK] LassoModel.pkl loaded")
except Exception as e:
    print(f"[WARNING] Could not load LassoModel: {e}")
    models['lasso'] = None

try:
    models['linear'] = joblib.load('LinearModel.pkl')
    print("[OK] LinearModel.pkl loaded")
except Exception as e:
    print(f"[WARNING] Could not load LinearModel: {e}")
    models['linear'] = None

try:
    models['random_forest'] = joblib.load('RandomForestModel.pkl')
    print("[OK] RandomForestModel.pkl loaded")
except Exception as e:
    print(f"[WARNING] Could not load RandomForestModel: {e}")
    models['random_forest'] = None

import json
try:
    with open('training_metrics.json', 'r') as f:
        training_metrics = json.load(f)
except Exception as e:
    training_metrics = {}

car = pd.read_csv('used_car.csv')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username == 'admin' and password == 'password':
            session['user'] = username
            return redirect(url_for('index'))
        else:
            flash('Invalid Credentials!', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    # Pre-populate dropdowns with cleaned data
    companies = sorted(car["brand"].fillna("Unknown").unique())
    models_by_brand = {
        brand: sorted(car.loc[car["brand"] == brand, "model"].fillna("Unknown").unique())
        for brand in companies
    }
    year = sorted(pd.to_numeric(car["model_year"], errors="coerce").dropna().astype(int).unique(), reverse=True)
    fuel_types = sorted(car["fuel_type"].fillna("Unknown").unique())
    transmissions = sorted(car["transmission"].fillna("Unknown").unique())
    ext_cols = sorted(car["ext_col"].fillna("Unknown").unique())
    int_cols = sorted(car["int_col"].fillna("Unknown").unique())
    accidents = sorted(car["accident"].fillna("Unknown").unique())
    clean_titles = sorted(car["clean_title"].fillna("Unknown").unique())

    companies.insert(0, "Select Brand")
    return render_template(
        "index.html",
        companies=companies,
        models_by_brand=models_by_brand,
        years=year,
        fuel_types=fuel_types,
        transmissions=transmissions,
        ext_cols=ext_cols,
        int_cols=int_cols,
        accidents=accidents,
        clean_titles=clean_titles
    )

@app.route('/predict', methods=['POST'])
@cross_origin()
@login_required
def predict():
    # Extract form data
    data = {
        "brand": request.form.get('company'),
        "model": request.form.get('car_models'),
        "model_year": request.form.get('year'),
        "milage": request.form.get('kilo_driven'),
        "fuel_type": request.form.get('fuel_type'),
        "engine": request.form.get('engine'),
        "transmission": request.form.get('transmission'),
        "ext_col": request.form.get('ext_col'),
        "int_col": request.form.get('int_col'),
        "accident": request.form.get('accident'),
        "clean_title": request.form.get('clean_title'),
    }

    # Convert to DataFrame
    payload = pd.DataFrame([data])

    # Get target model type
    model_type = request.form.get('model_type', 'lasso')
    active_model = models.get(model_type)

    if active_model is None:
        # Lazy load fallback in case the Flask reloader booted before the training script finished
        try:
            if model_type == 'random_forest':
                models['random_forest'] = joblib.load('RandomForestModel.pkl')
                active_model = models['random_forest']
            elif model_type == 'lasso':
                models['lasso'] = joblib.load('LassoModel.pkl')
                active_model = models['lasso']
            elif model_type == 'linear':
                models['linear'] = joblib.load('LinearModel.pkl')
                active_model = models['linear']
        except Exception:
            pass

    if active_model is None:
        return {"error": f"{model_type.title()} model not currently loaded in memory. Please restart your Flask server."}

    # 1. Pre-clean features using the same utility as training
    from used_car_model_utils import clean_features
    payload_clean = clean_features(payload)

    prediction = active_model.predict(payload_clean)[0]
    
    # 3. Calculate Local Explanations (XAI)
    explanations = []
    base_price = 0
    is_exact_dollar = True

    try:
        preprocessor = active_model.named_steps['preprocess']
        regressor = active_model.named_steps['regression']
        
        X_tf = preprocessor.transform(payload_clean)
        
        try:
            feat_names = preprocessor.get_feature_names_out()
        except AttributeError:
            feat_names = [f"Feature {i}" for i in range(X_tf.shape[1])]
            
        if hasattr(regressor, 'coef_'):
            # LINEAR / LASSO LOGIC
            coefs = regressor.coef_
            base_price = regressor.intercept_
            impacts = X_tf[0] * coefs
            
            for name, impact in zip(feat_names, impacts):
                if abs(impact) > 50: # Filter small impacts
                    clean_name = name.replace('cat__', '').replace('num__', '').replace('_', ' ').title()
                    if "Brand" in clean_name and len(clean_name.split(' ')) > 1:
                        clean_name = f"Brand: {clean_name.split(' ', 1)[1]}"
                    explanations.append({"feature": clean_name, "impact": float(impact)})
        else:
            # RANDOM FOREST LOGIC
            is_exact_dollar = True
            importances = regressor.feature_importances_
            base_price = 0
            
            for name, importance in zip(feat_names, importances):
                if importance > 0.005: 
                    clean_name = name.replace('cat__', '').replace('num__', '').replace('_', ' ').title()
                    if "Brand" in clean_name and len(clean_name.split(' ')) > 1:
                        clean_name = f"Brand: {clean_name.split(' ', 1)[1]}"
                    # Scale percentage importance directly into an approximate dollar impact using total price
                    explanations.append({"feature": clean_name, "impact": float(importance * prediction)})

        # Sort by absolute magnitude of impact
        explanations.sort(key=lambda x: abs(x['impact']), reverse=True)
        explanations = explanations[:6] # Top 6 factors
    except Exception as e:
        print(f"[XAI Error] {e}")
        pass
        
    return {
        "price": round(float(prediction), 2),
        "base_price": round(float(base_price), 2),
        "explanations": explanations,
        "is_exact_dollar": is_exact_dollar
    }

@app.route('/insights')
@login_required
def insights():
    global_features = []
    if model is not None:
        try:
            preprocessor = model.named_steps['preprocess']
            regressor = model.named_steps['regression']
            try:
                feat_names = preprocessor.get_feature_names_out()
            except AttributeError:
                feat_names = [f"Feature {i}" for i in range(len(regressor.coef_))]
                
            for name, coef in zip(feat_names, regressor.coef_):
                clean_name = name.replace('cat__', '').replace('num__', '').replace('_', ' ').title()
                global_features.append({"feature": clean_name, "importance": float(coef)})
                
            global_features.sort(key=lambda x: abs(x["importance"]), reverse=True)
            global_features = global_features[:15] # Top 15 global features
        except Exception as e:
            print(f"[XAI Global Error] {e}")
            
    return render_template('insights.html', global_features=global_features)

@app.route('/model_info')
@app.route('/model-info')
@login_required
def model_info():
    # Read fresh metrics if script was just run
    try:
        with open('training_metrics.json', 'r') as f:
            live_metrics = json.load(f)
    except:
        live_metrics = training_metrics
        
    return render_template('model_info.html', metrics=live_metrics)


if __name__ == '__main__':
    app.debug = False
    app.run(debug=False, use_reloader=False)
