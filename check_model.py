import sys
import os
_local_site_packages = os.path.join(os.getcwd(), ".ml_libs")
sys.path.insert(0, _local_site_packages)
import joblib
model = joblib.load('ProductionModel.pkl')
print(model.named_steps)
print(hasattr(model.named_steps['preprocess'], 'get_feature_names_out'))
