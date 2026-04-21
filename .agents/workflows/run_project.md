---
description: How to run the Car Price Predictor ML project
---

### Setup
1. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

### Running the Application
To start the Flask web server:
// turbo
```powershell
python application.py
```
The application will be available at `http://127.0.0.1:5000/`.

### Training the Model
If you want to retrain the model with fresh data:
// turbo
```powershell
python train_model_used_car.py
```
This will update `LinearRegressionModel.pkl` and `training_metrics.json`.
